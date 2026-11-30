param(
    [ValidateSet('Check','Test','Validate','Complete','Outcome','ValidateOutcome','Handoff','ValidateHandoff')][string]$Mode='Complete',
    [Parameter(Mandatory=$true)][string]$RunDirectory,
    [Parameter(Mandatory=$true)][int]$ExpectedMaps,
    [string]$Receipt='',
    [string]$HandoffReceipt=''
)
# Windows PowerShell 5.1 supplies the Windows Runtime notification projection.
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'

function Get-ContentHash([string]$Path) {
    $Stream=[IO.File]::OpenRead($Path)
    $Hasher=[Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($Hasher.ComputeHash($Stream)).Replace('-','').ToLowerInvariant() }
    finally { $Hasher.Dispose();$Stream.Dispose() }
}

function Get-CompletedRound {
    $State=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'status.json') | ConvertFrom-Json
    $Trained=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'trained_round.json') | ConvertFrom-Json
    $Round=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'round.json') | ConvertFrom-Json
    if (!$State.done -or $State.stage -ne 'done') { throw 'Ink round is not complete' }
    $Names=@($Trained.strips | Sort-Object -Unique)
    $Mapped=@($Round.maps.region | Sort-Object -Unique)
    if ($Names.Count -ne $ExpectedMaps -or @($Round.maps).Count -ne $ExpectedMaps -or
        @(Compare-Object $Names $Mapped).Count -ne 0 -or
        $Round.run -ne $Trained.run -or $Round.scroll -ne $Trained.scroll -or $Round.sheet -ne $Trained.sheet) {
        throw 'Completed maps do not cover the requested import'
    }
    $Model=Join-Path $RunDirectory "$($Trained.scroll)/fold_all/model.pth"
    $ModelHash=Get-ContentHash $Model
    foreach ($Map in $Round.maps) {
        $Evidence=Get-Content -Raw -LiteralPath ($Map.map+'.evidence.json') | ConvertFrom-Json
        if ($Evidence.model_sha256 -ne $ModelHash -or $Evidence.region.name -ne $Map.region) {
            throw "Wrong model or region in $($Map.region)"
        }
        $MapHash=Get-ContentHash $Map.map
        $Masks=Join-Path (Split-Path -Parent $Map.map) $Evidence.masks
        $MaskHash=Get-ContentHash $Masks
        if ($MapHash -ne $Evidence.map_sha256 -or $MaskHash -ne $Evidence.masks_sha256) {
            throw "Map or evidence checksum differs for $($Map.region)"
        }
    }
    return @{run=$Trained.run;scroll=$Trained.scroll;sheet=$Trained.sheet;maps=$Names.Count;
        model_sha256=$ModelHash;round_sha256=(Get-ContentHash (Join-Path $RunDirectory 'round.json'))}
}

function Get-RoundOutcome {
    try {
        $Result=Get-CompletedRound
        $Result.outcome='complete';$Result.notification_key=$Result.round_sha256
        return $Result
    } catch {
        $Failure=$_.Exception.Message
        $State=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'status.json') | ConvertFrom-Json
        $Trained=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'trained_round.json') | ConvertFrom-Json
        $MapsFile=Join-Path $RunDirectory 'round_maps.json'
        $MapCount=0
        if (Test-Path -LiteralPath $MapsFile) {
            $Published=Get-Content -Raw -LiteralPath $MapsFile | ConvertFrom-Json
            $MapCount=@($Published).Count
        }
        if ($State.error) { $Failure=$State.error }
        return @{run=$Trained.run;scroll=$Trained.scroll;sheet=$Trained.sheet;maps=$MapCount;
            outcome='incomplete';error=$Failure;notification_key="$($State.updated_utc):$MapCount`:$Failure"}
    }
}

function Get-HandoffOutcome {
    try {
        $Result=Get-CompletedRound
        $Packed=Get-Content -Raw -LiteralPath $HandoffReceipt | ConvertFrom-Json
        $Trained=Get-Content -Raw -LiteralPath (Join-Path $RunDirectory 'trained_round.json') | ConvertFrom-Json
        if ($Packed.status -ne 'complete' -or $Packed.runs -ne $Result.run -or
            @($Packed.lines).Count -ne $ExpectedMaps -or
            @(Compare-Object @($Packed.lines) @($Trained.strips)).Count -ne 0 -or
            $Packed.model_sha256 -notcontains $Result.model_sha256) {
            throw 'ZIP receipt does not cover this completed fine-tune and import'
        }
        $Archive=Get-Item -LiteralPath $Packed.zip
        if ($Archive.Length -ne $Packed.bytes -or $Packed.sha256 -notmatch '^[a-f0-9]{64}$' -or
            (Get-Content -Raw -LiteralPath ($Packed.zip+'.sha256')).Trim() -ne ($Packed.sha256+'  '+$Archive.Name)) {
            throw 'Published ZIP size or checksum receipt differs'
        }
        $Result.kind='handoff';$Result.outcome='complete';$Result.zip=$Packed.zip
        $Result.notification_key=$Packed.sha256
        return $Result
    } catch {
        $Result=Get-RoundOutcome
        $Result.kind='handoff';$Result.outcome='incomplete';$Result.error=$_.Exception.Message
        $Result.notification_key='handoff-error:'+$Result.error
        return $Result
    }
}

if ($Mode -in @('Validate','Complete')) {
    $Completion=Get-CompletedRound
    $Completion.outcome='complete';$Completion.notification_key=$Completion.round_sha256
}
if ($Mode -in @('Outcome','ValidateOutcome')) { $Completion=Get-RoundOutcome }
if ($Mode -in @('Handoff','ValidateHandoff')) { $Completion=Get-HandoffOutcome }
if ($Mode -in @('Validate','ValidateOutcome','ValidateHandoff')) { $Completion | ConvertTo-Json -Compress; exit 0 }
if (!$Receipt) { $Receipt=Join-Path $RunDirectory 'completion_notification.json' }
if ($Mode -in @('Complete','Outcome','Handoff') -and (Test-Path -LiteralPath $Receipt)) {
    $Previous=Get-Content -Raw -LiteralPath $Receipt | ConvertFrom-Json
    if ($Previous.accepted_by_windows -and $Previous.notification_key -eq $Completion.notification_key) {
        Write-Output 'Completion notification was already delivered'; exit 0
    }
}

$AppId='Vesuvius.InkContext'
$Registration="HKCU:/Software/Classes/AppUserModelId/$AppId"
if (!(Test-Path -LiteralPath $Registration)) {
    New-Item -Path $Registration -Force | Out-Null
    New-ItemProperty -LiteralPath $Registration -Name DisplayName -Value 'Vesuvius ink' -PropertyType String | Out-Null
    New-ItemProperty -LiteralPath $Registration -Name ShowInSettings -Value 1 -PropertyType DWord | Out-Null
}
[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime] | Out-Null
[Windows.UI.Notifications.ToastNotification,Windows.UI.Notifications,ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument,Windows.Data.Xml.Dom.XmlDocument,ContentType=WindowsRuntime] | Out-Null
$Notifier=[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($AppId)
$Setting=[string]$Notifier.get_Setting()
if ($Setting -ne 'Enabled') { throw "Completion notification unavailable: $Setting" }
if ($Mode -eq 'Check') { @{setting=$Setting;session=(Get-Process -Id $PID).SessionId}|ConvertTo-Json -Compress; exit 0 }

$Tag='ink-round-ready'
$Group=Split-Path -Leaf $RunDirectory
if ($Mode -eq 'Test') {
    $Title='Ink completion notification test';$Body='Silent delivery check; maps are still running.';$Tag='delivery-test'
} elseif ($Completion.kind -eq 'handoff') {
    if ($Completion.outcome -eq 'complete') {
        $Title="$($Completion.scroll) ink ZIP is ready"
        $Body="$($Completion.run): all $($Completion.maps) maps, annotations and close-up surfaces saved to $($Completion.zip)"
        $Tag='ink-handoff-ready'
    } else {
        $Title="$($Completion.scroll) ZIP delivery needs attention"
        $Body=$Completion.error;$Tag='ink-handoff-problem'
    }
} elseif ($Completion.outcome -ne 'complete') {
    $Title="$($Completion.scroll) ink maps stopped"
    $Body="$($Completion.maps) of $ExpectedMaps maps are published. Completed maps are kept. $($Completion.error)"
    $Tag='ink-round-problem'
} else {
    $Title="$($Completion.scroll) ink maps are ready"
    $Body="All $($Completion.maps) maps from $($Completion.run) are verified and back in the annotator. Select @ft: newest fine-tune."
}
$Title=[Security.SecurityElement]::Escape($Title)
$Body=[Security.SecurityElement]::Escape($Body)
$Xml=New-Object Windows.Data.Xml.Dom.XmlDocument
$Xml.LoadXml("<toast activationType='protocol' launch='http://127.0.0.1:8790/'><visual><binding template='ToastGeneric'><text>$Title</text><text>$Body</text></binding></visual><audio silent='true'/></toast>")
$Toast=[Windows.UI.Notifications.ToastNotification]::new($Xml)
$Toast.Tag=$Tag;$Toast.Group=$Group;$Toast.ExpirationTime=[DateTimeOffset]::Now.AddDays(7)
$Toast.SuppressPopup=($Mode -eq 'Test')
$History=[Windows.UI.Notifications.ToastNotificationManager]::History
try {
    $Notifier.Show($Toast)
    Start-Sleep -Seconds 2
    $Found=@($History.GetHistory($AppId) | Where-Object { $_.Tag -eq $Tag -and $_.Group -eq $Group })
    if ($Found.Count -ne 1) { throw 'Windows did not retain the completion notification' }
    $Evidence=@{utc=[DateTime]::UtcNow.ToString('o');accepted_by_windows=$true;mode=$Mode;session=(Get-Process -Id $PID).SessionId}
    if ($Mode -in @('Complete','Outcome','Handoff')) {
        foreach ($Key in $Completion.Keys) { $Evidence[$Key]=$Completion[$Key] }
        $Evidence|ConvertTo-Json|Set-Content -LiteralPath $Receipt -Encoding UTF8
    }
    $Evidence|ConvertTo-Json -Compress
} finally {
    if ($Mode -eq 'Test') { $History.Remove($Tag,$Group,$AppId) }
}

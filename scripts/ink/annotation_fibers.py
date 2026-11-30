"""Carry source-bound fiber data and unchanged producer evidence with a sheet.

Field channels are derived data, so they travel even in a --no-volume bundle.
Original producer paths remain historical facts inside the copied JSON files.
FIBERS.json maps those facts to the bundle's files; it does not rewrite identity
or claim that an arbitrary new close-up has sufficient field coverage.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath

SCHEMA = 'annotation-fibers-v1'
MANIFEST = 'FIBERS.json'
CONFIG_KEY = 'sheet_fiber_bundles'


def inside(root, relative):
    p = PurePosixPath(relative)
    if (not p.parts or p.is_absolute() or '..' in p.parts or ':' in relative or '\\' in relative
            or p.as_posix() != relative):
        raise ValueError(f'Unsafe fiber bundle path: {relative}')
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root) or result == root:
        raise ValueError(f'Fiber bundle path escapes its root: {relative}')
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stamp(path):
    st = Path(path).stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def validate_manifest(root):
    """Check the transport's structure/locations; byte verification is separate."""
    root = Path(root)
    manifest = read(root / MANIFEST)
    if manifest.get('schema') != SCHEMA or not isinstance(manifest.get('entries'), list):
        raise ValueError('Unsupported fiber bundle manifest')
    ids, destinations = set(), {}
    for entry in manifest['entries']:
        eid = entry.get('id')
        if (not isinstance(eid, str) or len(eid) != 64 or any(c not in '0123456789abcdef' for c in eid)
                or eid in ids or not entry.get('sheets')
                or entry.get('classification') not in ('qualified_source_archive', 'available_identity_only')):
            raise ValueError('Invalid or duplicate fiber bundle entry')
        ids.add(eid)
        field = inside(root, entry['field_root'])
        identity = entry['identity']
        if inside(root, identity['relative']) != field / 'inference_identity.json':
            raise ValueError('Fiber bundle identity belongs to a different field')
        origins = set()
        for item in entry['files']:
            path = inside(root, item['relative'])
            if (item['original_path'] in origins or type(item.get('bytes')) is not int or item['bytes'] < 0
                    or not isinstance(item.get('sha256'), str) or len(item['sha256']) != 64
                    or any(c not in '0123456789abcdef' for c in item['sha256'])):
                raise ValueError('Invalid or duplicate fiber artifact')
            origins.add(item['original_path'])
            key = str(path).casefold()
            pin = item['bytes'], item['sha256']
            if key in destinations and destinations[key] != pin:
                raise ValueError('Conflicting fiber bundle destinations')
            destinations[key] = pin
            if not path.is_file() or path.stat().st_size != item['bytes']:
                raise ValueError(f'Missing or truncated fiber bundle artifact: {path}')
        files = {f['relative']: f for f in entry['files']}
        if (identity['relative'] not in files or any(
                files[identity['relative']][k] != identity[k] for k in ('bytes', 'sha256'))):
            raise ValueError('Fiber identity has no matching transported byte record')
        available, missing = entry.get('available_chunks'), entry.get('missing_chunks')
        if not isinstance(available, list) or not isinstance(missing, list):
            raise ValueError('Fiber bundle needs explicit coverage')
        for keys in (available, missing):
            if len(keys) != len(set(keys)) or any(
                    len(k.split('/')) != 3 or not all(p.isdigit() and str(int(p)) == p for p in k.split('/'))
                    for k in keys):
                raise ValueError('Invalid fiber chunk keys')
        if set(available) & set(missing):
            raise ValueError('A fiber chunk cannot be both available and missing')
        for key in available:
            for channel in ('presence', 'nx', 'ny'):
                if f'{entry["field_root"]}/{channel}/0/{key}' not in files:
                    raise ValueError('Fiber bundle is missing a declared channel')
        for archive in entry.get('source_archives', []):
            proof = {f['original_path']: f for f in archive['proof_files']}
            record = archive['archive_record']
            if record['path'] not in proof or any(proof[record['path']][k] != record[k] for k in ('bytes', 'sha256')):
                raise ValueError('Missing original fiber archive proof')
            if any(files.get(f['relative']) != f for f in proof.values()):
                raise ValueError('Fiber proof is not part of the transported files')
        if entry['classification'] == 'qualified_source_archive' and not entry.get('source_archives'):
            raise ValueError('A source-archive field needs its producer proof')
        if entry.get('alignment_qualified') is not False or entry.get('native_domain_verified_for_new_source') is not False:
            raise ValueError('A data handoff cannot qualify a new close-up')
    return manifest


def bindings(root, destination=None):
    """Create receiving paths without modifying any transported producer JSON."""
    manifest = validate_manifest(root)
    dest = Path(destination or root).resolve()
    result = {}
    for entry in manifest['entries']:
        for sheet in entry['sheets']:
            result.setdefault(sheet, []).append(dict(manifest=str(dest / MANIFEST), entry=entry['id']))
    return result


def archive_files(record):
    """Explicit evidence closure; public RAW, old meshes and binaries stay out."""
    import closeup_final_recovery as R
    import closeup_native_field_evidence as E
    import fiber_field_identity as I
    archive, selection, coverage, plan, _, request, identity = E.archive_metadata(record)
    proof = {}

    def add(item):
        R.verify_file(item, 'Fiber transport evidence')
        key = item['path']
        pin = dict(path=key, bytes=item['bytes'], sha256=item['sha256'])
        if key in proof and proof[key] != pin:
            raise ValueError('Conflicting fiber evidence records')
        proof[key] = pin

    def visit(archive_record, seen):
        if archive_record['sha256'] in seen:
            raise ValueError('Cyclic archived fiber binding')
        seen = seen | {archive_record['sha256']}
        a, s, c, p, _, _, _ = E.archive_metadata(archive_record)
        for rec in (archive_record, a['selection'], s['identity'], s['coverage'], s['raw_provenance'],
                    c['producer_proof'], p['request'], p['source_record'], p['raw']['metadata']):
            add(rec)
        if a.get('verification_receipt'):
            add(a['verification_receipt'])
        raw = R.read(s['raw_provenance']['path'])
        if raw['schema'] == E.ARCHIVE_RAW_SCHEMA:
            visit(raw['archive'], seen)
        elif raw['schema'] == E.RAW_SCHEMA:
            for key in ('manifest', 'config', 'preflight', 'field_metadata'):
                add(raw[key])
            # Metadata may be used by the receiver to reconstruct the producer's
            # canonical RAW metadata digest. Bulk RAW bytes remain downloadable.
            payload = Path(raw['payload_root'])
            names = {'raw.zarr/.zgroup', 'raw.zarr/.zattrs', 'raw.zarr/0/.zarray', 'raw.zarr/0/.zattrs'}
            for row in R.read(raw['manifest']['path'])['files']:
                if row['relative'] in names:
                    for path in (payload / row['relative'], Path(row['original_source'])):
                        add(dict(path=str(path), bytes=row['bytes'], sha256=row['sha256']))
        else:
            raise ValueError('Unsupported fiber RAW proof for transport')

    visit(record, set())
    root = Path(selection['field_root']).resolve()
    field = {r['path']: deepcopy(r) for r in coverage['files']}
    for name in I.expected_metadata(identity):
        p = root / name
        field[str(p)] = R.file_record(p)
    field[selection['identity']['path']] = deepcopy(selection['identity'])
    return archive, selection, coverage, request, field, proof


class Bundle:
    def __init__(self, zip_module, cfg):
        self.Z, self.cfg = zip_module, cfg
        self.entries, self.files, self.stamps = {}, {}, {}

    def _add(self, source, relative, expected):
        source = Path(source)
        item = dict(original_path=expected['path'], relative=relative,
                    bytes=expected['bytes'], sha256=expected['sha256'])
        if relative in self.files and self.files[relative] != (source, item):
            raise ValueError('Fiber transport path collision')
        self.files[relative] = source, item
        self.stamps.setdefault(str(source), stamp(source))
        return item

    def archive(self, record, sheet):
        if record['sha256'] in self.entries:
            entry = self.entries[record['sha256']]
            if sheet not in entry['sheets']:
                raise ValueError('A source-bound fiber archive belongs to another sheet')
            return
        a, selection, coverage, _, field, proof = archive_files(record)
        if a['scope']['sheet'] != sheet:
            raise ValueError('Fiber archive belongs to another sheet')
        prefix = 'fibers/' + record['sha256'][:16]
        original_root = Path(selection['field_root']).resolve()
        rows, by_original = [], {}
        for path, pin in sorted(field.items()):
            arc = prefix + '/field/' + Path(path).relative_to(original_root).as_posix()
            row = self._add(path, arc, pin)
            rows.append(row)
            by_original[path] = row
        proof_rows = []
        for path, pin in sorted(proof.items()):
            row = by_original.get(path)
            if row is None:
                arc = f'{prefix}/proof/{len(proof_rows):03d}_{pin["sha256"][:16]}.json'
                row = self._add(path, arc, pin)
                rows.append(row)
                by_original[path] = row
            proof_rows.append(row)
        identity = by_original[selection['identity']['path']]
        self.entries[record['sha256']] = dict(id=record['sha256'], sheets=[sheet],
            classification='qualified_source_archive', original_field_root=str(original_root),
            field_root=prefix + '/field', identity={k: identity[k] for k in ('relative', 'bytes', 'sha256')},
            files=rows, available_chunks=sorted(coverage['required_chunks']), missing_chunks=[],
            source_archives=[dict(archive_record=deepcopy(record), proof_files=proof_rows)],
            alignment_qualified=False, native_domain_verified_for_new_source=False)

    def field(self, declaration, sheet):
        """Carry an existing direct-RAW field without inventing halo evidence.

        Its identity must name this exact source RAW store. The recipient keeps
        it as available data; only a separate source/halo proof can authorize
        native close-up reuse. Partial triplets remain explicitly missing.
        """
        import fiber_field_identity as I
        root = self.Z.TE.local_path(declaration['root']).resolve()
        raw = self.Z.TE.local_path(declaration['raw']).resolve()
        if not (raw / '.zarray').is_file():
            raw /= '0'
        identity_path = root / I.IDENTITY_FILE
        value = read(identity_path).get('identity') or {}
        source = value.get('raw') or {}
        if (I.canonical_path(raw) != source.get('path')
                or list(stamp(raw)[:2]) != source.get('directory_id')):
            raise ValueError('Sheet fiber field does not identify its source RAW; supply a source-bound archive')
        metadata = {'.zarray': read(raw / '.zarray')}
        for name in ('.zattrs', '../.zattrs', '../.zgroup'):
            if (raw / name).is_file():
                metadata[name] = read(raw / name)
        if I.digest(metadata) != source.get('metadata_sha256'):
            raise ValueError('Sheet fiber field RAW metadata differs from its identity')
        mode, _ = I.inspect_field(root, value)
        if mode != 'resume':
            raise ValueError('Sheet fiber field has no immutable inference identity')
        identity_pin = dict(path=str(identity_path), bytes=identity_path.stat().st_size,
                            sha256=hashlib.sha256(identity_path.read_bytes()).hexdigest())
        eid = I.digest(dict(identity=identity_pin['sha256'], original_field_root=str(root)))
        if eid in self.entries:
            if sheet not in self.entries[eid]['sheets']:
                self.entries[eid]['sheets'].append(sheet)
            return
        prefix = f'fibers/{eid[:16]}/field'
        rows, keys = [], {c: set() for c in ('presence', 'nx', 'ny')}
        for name in (*I.expected_metadata(value), I.IDENTITY_FILE):
            path = root / name
            data = path.read_bytes()
            pin = dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            rows.append(self._add(path, f'{prefix}/{name}', pin))
        if (root / 'meta.json').is_file():
            path = root / 'meta.json'
            data = path.read_bytes()
            rows.append(self._add(path, f'{prefix}/meta.json',
                                 dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())))
        for channel in keys:
            for path in sorted((root / channel / '0').rglob('*')):
                if not path.is_file() or path.name.startswith('.'):
                    continue
                parts = path.relative_to(root / channel / '0').parts
                if (len(parts) != 3 or any(not p.isdigit() or str(int(p)) != p for p in parts)
                        or path.stat().st_size != value['inference']['chunk'] ** 3):
                    raise ValueError(f'Incomplete or unexpected fiber payload: {path}')
                key = '/'.join(parts)
                if any(int(p) >= (n + value['inference']['chunk'] - 1) // value['inference']['chunk']
                       for p, n in zip(parts, source['shape'])):
                    raise ValueError('Fiber chunk is outside its declared RAW shape')
                keys[channel].add(key)
                rows.append(self._add(path, f'{prefix}/{channel}/0/{key}',
                                     dict(path=str(path), bytes=path.stat().st_size, sha256=None)))
        complete = set.intersection(*keys.values())
        partial = set.union(*keys.values()) - complete
        identity_row = next(r for r in rows if r['original_path'] == str(identity_path))
        self.entries[eid] = dict(id=eid, sheets=[sheet], classification='available_identity_only',
            original_field_root=str(root), field_root=prefix,
            identity={k: identity_row[k] for k in ('relative', 'bytes', 'sha256')}, files=rows,
            available_chunks=sorted(complete), missing_chunks=sorted(partial),
            coverage_scope='Present triplets only; unsampled source domains remain unknown', source_archives=[],
            alignment_qualified=False, native_domain_verified_for_new_source=False)

    def imported(self, ref, sheet):
        root = self.Z.TE.local_path(ref['manifest']).parent
        entries = validate_manifest(root)['entries']
        matches = [e for e in entries if e['id'] == ref['entry'] and sheet in e['sheets']]
        if len(matches) != 1:
            raise ValueError('Imported sheet fiber reference is absent or ambiguous')
        entry = deepcopy(matches[0])
        entry['sheets'] = [sheet]
        if entry['id'] in self.entries:
            old = self.entries[entry['id']]
            if {k: v for k, v in old.items() if k != 'sheets'} != {k: v for k, v in entry.items() if k != 'sheets'}:
                raise ValueError('Conflicting imported fiber entries')
            if sheet not in old['sheets']:
                old['sheets'].append(sheet)
            return
        for f in entry['files']:
            self._add(inside(root, f['relative']), f['relative'],
                      dict(path=f['original_path'], bytes=f['bytes'], sha256=f['sha256']))
        self.entries[entry['id']] = entry

    def collect(self, sheets):
        import closeup_final_recovery as R
        contexts = self.Z.TE.config_file('configs/annotator/closeup_contexts.json', 'CLOSEUP_CONTEXTS')
        contexts = read(contexts) if contexts.is_file() else {}
        configured = {s['sheet']: s for s in self.cfg.get('sheets', [])}
        for sheet in sorted(sheets):
            ctx = contexts.get(sheet) or configured.get(sheet, {}).get('closeup') or {}
            imported = ((self.cfg.get(CONFIG_KEY) or {}).get(sheet)
                        or ctx.get('fiber_bundles') or [])
            if imported:
                for ref in imported:
                    self.imported(ref, sheet)
            archives = list((self.cfg.get('sheet_fiber_archives') or {}).get(sheet, []))
            archives.extend(ctx.get('fiber_archives') or [])
            policy = ctx.get('native_completed_alignment')
            # Imported entries replace the old machine's release fallback.
            # Explicit data acquired on this receiver still joins the bundle.
            if policy and not imported:
                R.verify_file(policy['release'], 'Sheet fiber release')
                release = R.read(policy['release']['path'])
                if release.get('field_archive'):
                    archives.append(release['field_archive'])
            for rec in archives:
                self.archive(rec, sheet)
            fields = list((self.cfg.get('sheet_fiber_fields') or {}).get(sheet, []))
            fields.extend(ctx.get('fiber_fields') or [])
            for declaration in fields:
                self.field(declaration, sheet)

    def write(self, writer, lines):
        sheets = {r['sheet'] for r in lines if r.get('sheet')}
        self.collect(sheets)
        return self.write_collected(writer, sheets)

    def write_collected(self, writer, sheets):
        """Write an explicitly selected field set, also usable by data builders."""
        for n, (arc, (path, pin)) in enumerate(sorted(self.files.items())):
            if n % 128 == 0:
                self.Z.PP.report('fibers', f'{n + 1}/{len(self.files)} field and proof files')
            writer.add_file(path, arc)
            if ((pin['sha256'] is not None and writer.sha[arc] != pin['sha256'])
                    or writer.size[arc] != pin['bytes']):
                raise ValueError(f'Fiber artifact changed or differs from its producer proof: {path}')
            pin['sha256'] = writer.sha[arc]
        for path, before in self.stamps.items():
            if stamp(path) != before:
                raise ValueError(f'Fiber artifact changed during handoff: {path}')
        entries = sorted(self.entries.values(), key=lambda e: e['id'])
        present = {s for e in entries for s in e['sheets']}
        writer.add_json(MANIFEST, dict(schema=SCHEMA, entries=entries,
            sheets_without_fiber_data=sorted(sheets - present), public_raw_carried=False))
        return dict(manifest=MANIFEST, entries=len(entries), files=len(self.files),
                    bytes=sum(pin['bytes'] for _, pin in self.files.values()),
                    sheets_without_fiber_data=sorted(sheets - present))

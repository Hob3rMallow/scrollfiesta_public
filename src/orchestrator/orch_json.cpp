#include "orch_json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace orch {

const Json *Json::get(const std::string &key) const
{
    if (type != Object) return nullptr;
    for (const auto &kv : o) if (kv.first == key) return &kv.second;
    return nullptr;
}

Json *Json::get(const std::string &key)
{
    if (type != Object) return nullptr;
    for (auto &kv : o) if (kv.first == key) return &kv.second;
    return nullptr;
}

Json &Json::set(const std::string &key, const Json &v)
{
    if (type != Object) { *this = object(); }
    for (auto &kv : o) if (kv.first == key) { kv.second = v; return kv.second; }
    o.emplace_back(key, v);
    return o.back().second;
}

std::string Json::str(const std::string &key, const std::string &def) const
{
    const Json *v = get(key);
    return v && v->type == String ? v->s : def;
}

double Json::num(const std::string &key, double def) const
{
    const Json *v = get(key);
    return v && v->type == Number ? v->n : def;
}

int64_t Json::i64(const std::string &key, int64_t def) const
{
    const Json *v = get(key);
    return v && v->type == Number && std::isfinite(v->n) ? (int64_t)std::llround(v->n) : def;
}

bool Json::flag(const std::string &key, bool def) const
{
    const Json *v = get(key);
    return v && v->type == Bool ? v->b : def;
}

/* The length of the well-formed UTF-8 sequence starting at s[i] (RFC 3629: no overlongs, no surrogates, nothing past
 * U+10FFFF), or 0 when the byte there does not start one. */
static size_t utf8_sequence(const std::string &s, size_t i)
{
    const unsigned char c = (unsigned char)s[i];
    size_t n = 0;
    unsigned char lo = 0x80, hi = 0xBF;              /* the allowed range of the second byte */
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) n = 2;
    else if (c == 0xE0) { n = 3; lo = 0xA0; }
    else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) n = 3;
    else if (c == 0xED) { n = 3; hi = 0x9F; }
    else if (c == 0xF0) { n = 4; lo = 0x90; }
    else if (c >= 0xF1 && c <= 0xF3) n = 4;
    else if (c == 0xF4) { n = 4; hi = 0x8F; }
    else return 0;
    if (i + n > s.size()) return 0;
    for (size_t k = 1; k < n; k++) {
        const unsigned char b = (unsigned char)s[i + k];
        if (k == 1 ? (b < lo || b > hi) : (b < 0x80 || b > 0xBF)) return 0;
    }
    return n;
}

/* A byte that is not part of well-formed UTF-8, read as Windows-1252 (the code page a Windows job's console output,
 * or a client's Latin-1 body, carries); its five unassigned bytes become U+FFFD. */
static unsigned cp1252_code_point(unsigned char c)
{
    static const unsigned short high[32] = {
        0x20AC, 0xFFFD, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0xFFFD,
        0x017D, 0xFFFD, 0xFFFD, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A,
        0x0153, 0xFFFD, 0x017E, 0x0178};
    return (c >= 0x80 && c <= 0x9F) ? high[c - 0x80] : c;
}

/* 2026-11-15 (the user: "yes, fix the orch"): the output is always valid UTF-8. Before, every byte >= 0x20 was copied
 * as it came, so a job whose log line held a cp1252 byte (59139 and 59326 printed a middle dot, 0xB7) put invalid
 * UTF-8 into /api/jobs, and every strict client of the list failed (UnicodeDecodeError: the PHerc1545 intake queued
 * no base maps). Well-formed sequences pass unchanged; any other byte is written as the \u escape of its cp1252 code
 * point. The store writes through here too, so a saved record is cleaned at its next save. */
std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 2);
    for (size_t i = 0; i < s.size(); ) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': out += "\\\""; i++; continue;
        case '\\': out += "\\\\"; i++; continue;
        case '\n': out += "\\n"; i++; continue;
        case '\r': out += "\\r"; i++; continue;
        case '\t': out += "\\t"; i++; continue;
        case '\b': out += "\\b"; i++; continue;
        case '\f': out += "\\f"; i++; continue;
        default: break;
        }
        if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
            i++;
            continue;
        }
        const size_t n = utf8_sequence(s, i);
        if (n) {
            out.append(s, i, n);
            i += n;
            continue;
        }
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\u%04x", cp1252_code_point(c));
        out += buf;
        i++;
    }
    return out;
}

static void dump_number(double v, std::string &out)
{
    if (!std::isfinite(v)) { out += "null"; return; }
    char buf[40];
    if (std::fabs(v) < 9007199254740992.0 && v == std::floor(v)) std::snprintf(buf, sizeof buf, "%.0f", v);
    else std::snprintf(buf, sizeof buf, "%.17g", v);
    out += buf;
}

static void dump_value(const Json &j, std::string &out, bool pretty, int depth)
{
    auto indent = [&](int d) { if (pretty) { out += '\n'; out.append((size_t)d * 2, ' '); } };
    switch (j.type) {
    case Json::Null: out += "null"; break;
    case Json::Bool: out += j.b ? "true" : "false"; break;
    case Json::Number: dump_number(j.n, out); break;
    case Json::String: out += '"'; out += json_escape(j.s); out += '"'; break;
    case Json::Array:
        out += '[';
        for (size_t i = 0; i < j.a.size(); i++) {
            if (i) out += ',';
            indent(depth + 1);
            dump_value(j.a[i], out, pretty, depth + 1);
        }
        if (!j.a.empty()) indent(depth);
        out += ']';
        break;
    case Json::Object:
        out += '{';
        for (size_t i = 0; i < j.o.size(); i++) {
            if (i) out += ',';
            indent(depth + 1);
            out += '"'; out += json_escape(j.o[i].first); out += pretty ? "\": " : "\":";
            dump_value(j.o[i].second, out, pretty, depth + 1);
        }
        if (!j.o.empty()) indent(depth);
        out += '}';
        break;
    }
}

std::string Json::dump(bool pretty) const
{
    std::string out;
    dump_value(*this, out, pretty, 0);
    return out;
}

namespace {

struct Parser {
    const std::string &t;
    size_t i = 0;
    const char *err = nullptr;
    explicit Parser(const std::string &text) : t(text) {}

    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) i++; }
    bool fail(const char *e) { if (!err) err = e; return false; }

    static void utf8(uint32_t cp, std::string &out)
    {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
        else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    }

    bool hex4(uint32_t &v)
    {
        if (i + 4 > t.size()) return fail("truncated \\u escape");
        v = 0;
        for (int k = 0; k < 4; k++) {
            char c = t[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return fail("bad hex digit in \\u escape");
        }
        return true;
    }

    bool string(std::string &out)
    {
        if (i >= t.size() || t[i] != '"') return fail("expected '\"'");
        i++;
        while (i < t.size()) {
            char c = t[i++];
            if (c == '"') return true;
            if ((unsigned char)c < 0x20) return fail("control character in string");
            if (c != '\\') { out += c; continue; }
            if (i >= t.size()) break;
            char e = t[i++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t cp = 0;
                if (!hex4(cp)) return false;
                if (cp >= 0xD800 && cp < 0xDC00) {
                    uint32_t lo = 0;
                    if (i + 2 > t.size() || t[i] != '\\' || t[i + 1] != 'u') return fail("unpaired surrogate");
                    i += 2;
                    if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return fail("bad low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(cp, out);
                break;
            }
            default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    bool value(Json &v, int depth)
    {
        if (depth > 200) return fail("nesting too deep");
        ws();
        if (i >= t.size()) return fail("unexpected end");
        char c = t[i];
        if (c == '{') {
            i++;
            v = Json::object();
            ws();
            if (i < t.size() && t[i] == '}') { i++; return true; }
            for (;;) {
                ws();
                std::string key;
                if (!string(key)) return false;
                ws();
                if (i >= t.size() || t[i] != ':') return fail("expected ':'");
                i++;
                Json item;
                if (!value(item, depth + 1)) return false;
                v.o.emplace_back(std::move(key), std::move(item));
                ws();
                if (i < t.size() && t[i] == ',') { i++; continue; }
                if (i < t.size() && t[i] == '}') { i++; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            i++;
            v = Json::array();
            ws();
            if (i < t.size() && t[i] == ']') { i++; return true; }
            for (;;) {
                Json item;
                if (!value(item, depth + 1)) return false;
                v.a.push_back(std::move(item));
                ws();
                if (i < t.size() && t[i] == ',') { i++; continue; }
                if (i < t.size() && t[i] == ']') { i++; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v = Json::string(""); return string(v.s); }
        if (t.compare(i, 4, "true") == 0) { i += 4; v = Json::boolean(true); return true; }
        if (t.compare(i, 5, "false") == 0) { i += 5; v = Json::boolean(false); return true; }
        if (t.compare(i, 4, "null") == 0) { i += 4; v = Json(); return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = i;
            if (t[i] == '-') i++;
            while (i < t.size() && ((t[i] >= '0' && t[i] <= '9') || t[i] == '.' || t[i] == 'e' || t[i] == 'E' || t[i] == '+' || t[i] == '-')) i++;
            std::string num = t.substr(start, i - start);
            char *end = nullptr;
            double d = std::strtod(num.c_str(), &end);
            if (!end || *end) return fail("bad number");
            v = Json::number(d);
            return true;
        }
        return fail("unexpected character");
    }
};

}  // namespace

const char *json_parse(const std::string &text, Json &out, size_t *at)
{
    Parser p(text);
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) p.i = 3;     /* a UTF-8 BOM (a record edited in Notepad or PowerShell 5) */
    Json v;
    if (p.value(v, 0)) {
        p.ws();
        if (p.i != text.size()) p.fail("trailing characters");
    }
    if (at) *at = p.i;
    if (p.err) return p.err;
    out = std::move(v);
    return nullptr;
}

int json_selftest()
{
    int fails = 0;
    const char *text = "{\"a\":1,\"b\":[true,false,null,\"x\\ny\"],\"c\":{\"d\":-2.5e3,\"e\":\"\\u00e9\\ud83d\\ude00\"},\"big\":9007199254740991}";
    Json j;
    if (json_parse(text, j)) { std::fprintf(stderr, "  orch_json: parse failed\n"); return 1; }
    fails += j.i64("a") != 1;
    fails += j.get("b") == nullptr || j.get("b")->a.size() != 4 || !j.get("b")->a[0].b || j.get("b")->a[3].s != "x\ny";
    fails += j.get("c") == nullptr || j.get("c")->num("d") != -2500.0;
    fails += j.get("c") == nullptr || j.get("c")->str("e") != "\xC3\xA9\xF0\x9F\x98\x80";
    fails += j.i64("big") != 9007199254740991LL;
    Json back;
    fails += json_parse(j.dump(), back) != nullptr || back.dump() != j.dump();
    fails += json_parse(j.dump(true), back) != nullptr || back.dump() != j.dump();
    /* refusals */
    const char *bad[] = {"{", "[1,]", "{\"a\" 1}", "\"\\x\"", "01x", "{\"a\":1} 2", "\"\\ud83d\""};
    for (const char *b : bad) { Json x; fails += json_parse(b, x) == nullptr; }
    Json o = Json::object();
    o.set("k", Json::number(3)).n += 1;
    o.set("k", Json::string("v"));
    fails += o.o.size() != 1 || o.str("k") != "v";
    Json bom;
    fails += json_parse("\xEF\xBB\xBF{\"id\":3}", bom) != nullptr || bom.i64("id") != 3;
    /* 2026-11-15: always valid UTF-8 out -- well-formed sequences unchanged, any other byte as its cp1252 \u escape */
    struct { const char *in; const char *want; } esc[] = {
        {"Line 134 \xB7 left", "Line 134 \\u00b7 left"},                  /* the middle dot of jobs 59139 / 59326 */
        {"caf\xC3\xA9 \xF0\x9F\x98\x80 \xE2\x80\x94", "caf\xC3\xA9 \xF0\x9F\x98\x80 \xE2\x80\x94"},   /* valid: kept */
        {"a\x97" "b\x81" "c\x80", "a\\u2014b\\ufffdc\\u20ac"},          /* cp1252's high block, an unassigned byte */
        {"\xE2\x82", "\\u00e2\\u201a"},                                 /* a truncated sequence */
        {"\xC0\x80", "\\u00c0\\u20ac"},                                 /* an overlong NUL */
        {"\xED\xA0\x80", "\\u00ed\\u00a0\\u20ac"},                      /* a UTF-8-encoded surrogate */
        {"\xF4\x90\x80\x80", "\\u00f4\\ufffd\\u20ac\\u20ac"},           /* past U+10FFFF (0x90: unassigned in cp1252) */
        {"q\"\\\n\x01", "q\\\"\\\\\\n\\u0001"},                          /* the old escapes unchanged */
    };
    for (const auto &e : esc) {
        const std::string got = json_escape(e.in);
        if (got != e.want) { std::fprintf(stderr, "  orch_json: json_escape(%s) -> %s\n", e.want, got.c_str()); fails++; }
    }
    {   /* a string holding a stray byte dumps to JSON that parses back to valid UTF-8 with the byte's code point */
        Json rec = Json::object();
        rec.set("last_line", Json::string("18 Line 134 \xB7 left \xB7 into the 42"));
        Json again, twice;
        fails += json_parse(rec.dump(), again) != nullptr || again.str("last_line") != "18 Line 134 \xC2\xB7 left \xC2\xB7 into the 42";
        /* once normalised, saving is stable: the reloaded record dumps, reloads and dumps to the same text */
        fails += json_parse(again.dump(), twice) != nullptr || twice.dump() != again.dump();
    }
    std::fprintf(stderr, "  orch_json selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch

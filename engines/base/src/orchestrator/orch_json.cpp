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

std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
            else out += (char)c;
        }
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
    std::fprintf(stderr, "  orch_json selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch

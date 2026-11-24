#ifndef ORCH_JSON_H
#define ORCH_JSON_H

/* orch_json -- the orchestrator's JSON value: parse, build, dump.
 *
 * Small and strict: objects keep their key order (job files and API replies
 * read in the order they were written), numbers are doubles (job ids, byte
 * counts and timestamps stay exact below 2^53), strings are UTF-8 with the
 * standard escapes (\uXXXX decoded to UTF-8, surrogate pairs included). */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace orch {

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    Json() = default;
    static Json boolean(bool v) { Json j; j.type = Bool; j.b = v; return j; }
    static Json number(double v) { Json j; j.type = Number; j.n = v; return j; }
    static Json string(const std::string &v) { Json j; j.type = String; j.s = v; return j; }
    static Json array() { Json j; j.type = Array; return j; }
    static Json object() { Json j; j.type = Object; return j; }

    /* object access: get() returns nullptr when absent; set() replaces or appends */
    const Json *get(const std::string &key) const;
    Json *get(const std::string &key);
    Json &set(const std::string &key, const Json &v);
    Json &push(const Json &v) { a.push_back(v); return a.back(); }

    /* typed reads with defaults (a missing member or a type mismatch gives def) */
    std::string str(const std::string &key, const std::string &def = "") const;
    double num(const std::string &key, double def = 0) const;
    int64_t i64(const std::string &key, int64_t def = 0) const;
    bool flag(const std::string &key, bool def = false) const;

    std::string dump(bool pretty = false) const;
};

/* nullptr on success; else a static diagnostic, with *at the byte offset of the error */
const char *json_parse(const std::string &text, Json &out, size_t *at = nullptr);

std::string json_escape(const std::string &s);

int json_selftest();

}  // namespace orch

#endif

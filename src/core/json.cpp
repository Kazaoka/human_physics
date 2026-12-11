#include "core/json.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace human_sim {

namespace {

constexpr std::size_t kMaxJsonNestingDepth = 64;
constexpr std::size_t kMaxJsonInputBytes = 1024 * 1024;

void appendIndent(std::string& output, std::size_t indentLevel) {
    output.append(indentLevel * 2, ' ');
}

void appendEscapedJsonString(std::string& output, std::string_view str) {
    output.push_back('"');
    for (const unsigned char ch : str) {
        switch (ch) {
            case '"':
                output.append("\\\"");
                break;
            case '\\':
                output.append("\\\\");
                break;
            case '\b':
                output.append("\\b");
                break;
            case '\f':
                output.append("\\f");
                break;
            case '\n':
                output.append("\\n");
                break;
            case '\r':
                output.append("\\r");
                break;
            case '\t':
                output.append("\\t");
                break;
            default:
                if (ch < 0x20U) {
                    constexpr char kHexDigits[] = "0123456789abcdef";
                    output.append("\\u00");
                    output.push_back(kHexDigits[(ch >> 4U) & 0x0FU]);
                    output.push_back(kHexDigits[ch & 0x0FU]);
                } else {
                    output.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    output.push_back('"');
}

class JsonParser {
public:
    explicit JsonParser(std::string_view input) noexcept : input_(input) {}

    [[nodiscard]] JsonParseResult parse() {
        if (input_.size() > kMaxJsonInputBytes) {
            return makeError("JSON input exceeds maximum allowed byte length");
        }
        skipWhitespace();
        if (isAtEnd()) {
            return makeError("JSON input is empty");
        }

        JsonValue rootValue;
        if (!parseValue(rootValue, 0)) {
            return JsonParseResult{false, {}, errorMessage_, cursor_};
        }

        skipWhitespace();
        if (!isAtEnd()) {
            return makeError("Unexpected trailing characters after root JSON value");
        }

        return JsonParseResult{true, std::move(rootValue), {}, 0};
    }

private:
    [[nodiscard]] bool isAtEnd() const noexcept {
        return cursor_ >= input_.size();
    }

    [[nodiscard]] char peek() const noexcept {
        return isAtEnd() ? '\0' : input_[cursor_];
    }

    char advance() noexcept {
        return isAtEnd() ? '\0' : input_[cursor_++];
    }

    void skipWhitespace() noexcept {
        while (!isAtEnd()) {
            const char ch = input_[cursor_];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                ++cursor_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] JsonParseResult makeError(std::string message) const {
        return JsonParseResult{false, {}, std::move(message), cursor_};
    }

    bool setError(std::string message) {
        errorMessage_ = std::move(message);
        return false;
    }

    [[nodiscard]] bool parseValue(JsonValue& outValue, std::size_t depth) {
        if (depth > kMaxJsonNestingDepth) {
            return setError("Maximum JSON nesting depth exceeded");
        }

        skipWhitespace();
        if (isAtEnd()) {
            return setError("Unexpected end of input while parsing JSON value");
        }

        const char ch = peek();
        if (ch == '{') {
            return parseObject(outValue, depth + 1);
        }
        if (ch == '[') {
            return parseArray(outValue, depth + 1);
        }
        if (ch == '"') {
            std::string strVal;
            if (!parseString(strVal)) {
                return false;
            }
            outValue = JsonValue(std::move(strVal));
            return true;
        }
        if (ch == 't') {
            return parseLiteral("true", JsonValue(true), outValue);
        }
        if (ch == 'f') {
            return parseLiteral("false", JsonValue(false), outValue);
        }
        if (ch == 'n') {
            return parseLiteral("null", JsonValue(nullptr), outValue);
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            return parseNumber(outValue);
        }

        return setError("Unexpected character in JSON value");
    }

    [[nodiscard]] bool parseLiteral(
        std::string_view literalText,
        JsonValue literalValue,
        JsonValue& outValue) {
        if (input_.substr(cursor_, literalText.size()) != literalText) {
            return setError("Invalid literal token in JSON");
        }
        cursor_ += literalText.size();
        outValue = std::move(literalValue);
        return true;
    }

    [[nodiscard]] bool parseString(std::string& outString) {
        if (advance() != '"') {
            return setError("Expected opening quote for JSON string");
        }
        outString.clear();
        while (!isAtEnd()) {
            const char ch = advance();
            if (ch == '"') {
                return true;
            }
            if (static_cast<unsigned char>(ch) < 0x20U) {
                return setError("Unescaped control character in JSON string");
            }
            if (ch == '\\') {
                if (isAtEnd()) {
                    return setError("Untruncated escape sequence in JSON string");
                }
                const char escaped = advance();
                switch (escaped) {
                    case '"':
                        outString.push_back('"');
                        break;
                    case '\\':
                        outString.push_back('\\');
                        break;
                    case '/':
                        outString.push_back('/');
                        break;
                    case 'b':
                        outString.push_back('\b');
                        break;
                    case 'f':
                        outString.push_back('\f');
                        break;
                    case 'n':
                        outString.push_back('\n');
                        break;
                    case 'r':
                        outString.push_back('\r');
                        break;
                    case 't':
                        outString.push_back('\t');
                        break;
                    case 'u': {
                        if (cursor_ + 4 > input_.size()) {
                            return setError("Incomplete unicode escape in JSON string");
                        }
                        unsigned int codePoint = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char hexChar = advance();
                            codePoint <<= 4U;
                            if (hexChar >= '0' && hexChar <= '9') {
                                codePoint |= static_cast<unsigned int>(hexChar - '0');
                            } else if (hexChar >= 'a' && hexChar <= 'f') {
                                codePoint |= static_cast<unsigned int>(hexChar - 'a' + 10);
                            } else if (hexChar >= 'A' && hexChar <= 'F') {
                                codePoint |= static_cast<unsigned int>(hexChar - 'A' + 10);
                            } else {
                                return setError("Invalid hex digit in JSON unicode escape");
                            }
                        }
                        if (codePoint <= 0x7FU) {
                            outString.push_back(static_cast<char>(codePoint));
                        } else if (codePoint <= 0x7FFU) {
                            outString.push_back(static_cast<char>(0xC0U | ((codePoint >> 6U) & 0x1FU)));
                            outString.push_back(static_cast<char>(0x80U | (codePoint & 0x3FU)));
                        } else {
                            outString.push_back(static_cast<char>(0xE0U | ((codePoint >> 12U) & 0x0FU)));
                            outString.push_back(static_cast<char>(0x80U | ((codePoint >> 6U) & 0x3FU)));
                            outString.push_back(static_cast<char>(0x80U | (codePoint & 0x3FU)));
                        }
                        break;
                    }
                    default:
                        return setError("Invalid escape character in JSON string");
                }
            } else {
                outString.push_back(ch);
            }
        }
        return setError("Unterminated JSON string");
    }

    [[nodiscard]] bool parseNumber(JsonValue& outValue) {
        const std::size_t startPos = cursor_;
        if (peek() == '-') {
            advance();
        }
        if (isAtEnd()) {
            return setError("Incomplete negative number in JSON");
        }
        if (peek() == '0') {
            advance();
        } else if (peek() >= '1' && peek() <= '9') {
            while (peek() >= '0' && peek() <= '9') {
                advance();
            }
        } else {
            return setError("Invalid number format in JSON");
        }

        if (peek() == '.') {
            advance();
            if (!(peek() >= '0' && peek() <= '9')) {
                return setError("Expected digits after decimal point in JSON number");
            }
            while (peek() >= '0' && peek() <= '9') {
                advance();
            }
        }

        if (peek() == 'e' || peek() == 'E') {
            advance();
            if (peek() == '+' || peek() == '-') {
                advance();
            }
            if (!(peek() >= '0' && peek() <= '9')) {
                return setError("Expected digits in exponent of JSON number");
            }
            while (peek() >= '0' && peek() <= '9') {
                advance();
            }
        }

        const std::string_view token = input_.substr(startPos, cursor_ - startPos);
        double parsedNumber = 0.0;
        const auto [ptr, ec] = std::from_chars(
            token.data(),
            token.data() + token.size(),
            parsedNumber);
        if (ec != std::errc{} || ptr != token.data() + token.size() || !std::isfinite(parsedNumber)) {
            return setError("Numeric overflow or non-finite number in JSON");
        }
        outValue = JsonValue(parsedNumber);
        return true;
    }

    [[nodiscard]] bool parseArray(JsonValue& outValue, std::size_t depth) {
        if (advance() != '[') {
            return setError("Expected '[' at start of JSON array");
        }
        JsonArray elements;
        skipWhitespace();
        if (peek() == ']') {
            advance();
            outValue = JsonValue(std::move(elements));
            return true;
        }
        while (true) {
            JsonValue element;
            if (!parseValue(element, depth)) {
                return false;
            }
            elements.push_back(std::move(element));
            skipWhitespace();
            if (peek() == ',') {
                advance();
                continue;
            }
            if (peek() == ']') {
                advance();
                outValue = JsonValue(std::move(elements));
                return true;
            }
            return setError("Expected ',' or ']' in JSON array");
        }
    }

    [[nodiscard]] bool parseObject(JsonValue& outValue, std::size_t depth) {
        if (advance() != '{') {
            return setError("Expected '{' at start of JSON object");
        }
        JsonObject members;
        skipWhitespace();
        if (peek() == '}') {
            advance();
            outValue = JsonValue(std::move(members));
            return true;
        }
        while (true) {
            skipWhitespace();
            if (peek() != '"') {
                return setError("Expected string key in JSON object");
            }
            std::string key;
            if (!parseString(key)) {
                return false;
            }
            skipWhitespace();
            if (advance() != ':') {
                return setError("Expected ':' after key in JSON object");
            }
            JsonValue memberValue;
            if (!parseValue(memberValue, depth)) {
                return false;
            }
            members[std::move(key)] = std::move(memberValue);
            skipWhitespace();
            if (peek() == ',') {
                advance();
                continue;
            }
            if (peek() == '}') {
                advance();
                outValue = JsonValue(std::move(members));
                return true;
            }
            return setError("Expected ',' or '}' in JSON object");
        }
    }

    std::string_view input_;
    std::size_t cursor_{0};
    std::string errorMessage_;
};

} // namespace

bool JsonValue::asBool(bool defaultValue) const noexcept {
    if (const auto* val = std::get_if<bool>(&storage_)) {
        return *val;
    }
    return defaultValue;
}

double JsonValue::asNumber(double defaultValue) const noexcept {
    if (const auto* val = std::get_if<double>(&storage_)) {
        return *val;
    }
    return defaultValue;
}

const std::string& JsonValue::asString() const {
    if (const auto* val = std::get_if<std::string>(&storage_)) {
        return *val;
    }
    throw std::logic_error("JsonValue is not a string");
}

std::string JsonValue::asStringOr(std::string_view defaultValue) const {
    if (const auto* val = std::get_if<std::string>(&storage_)) {
        return *val;
    }
    return std::string(defaultValue);
}

const JsonArray& JsonValue::asArray() const {
    if (const auto* val = std::get_if<JsonArray>(&storage_)) {
        return *val;
    }
    throw std::logic_error("JsonValue is not an array");
}

const JsonObject& JsonValue::asObject() const {
    if (const auto* val = std::get_if<JsonObject>(&storage_)) {
        return *val;
    }
    throw std::logic_error("JsonValue is not an object");
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    const auto* obj = std::get_if<JsonObject>(&storage_);
    if (obj == nullptr) {
        return nullptr;
    }
    const auto it = obj->find(std::string(key));
    if (it == obj->end()) {
        return nullptr;
    }
    return &it->second;
}

bool JsonValue::contains(std::string_view key) const noexcept {
    return find(key) != nullptr;
}

std::string JsonValue::serialize(bool prettyPrint) const {
    std::string output;
    serializeInternal(output, prettyPrint, 0);
    return output;
}

void JsonValue::serializeInternal(
    std::string& output,
    bool prettyPrint,
    std::size_t indentLevel) const {
    if (isNull()) {
        output.append("null");
        return;
    }
    if (isBool()) {
        output.append(asBool() ? "true" : "false");
        return;
    }
    if (isNumber()) {
        const double num = asNumber();
        if (!std::isfinite(num)) {
            output.append("null");
            return;
        }
        const double rounded = std::round(num);
        if (std::abs(num - rounded) == 0.0 &&
             std::abs(num) < 9007199254740991.0) {
            output.append(std::to_string(static_cast<std::int64_t>(rounded)));
        } else {
            std::ostringstream oss;
            oss << std::setprecision(10) << num;
            output.append(oss.str());
        }
        return;
    }
    if (isString()) {
        appendEscapedJsonString(output, asString());
        return;
    }
    if (isArray()) {
        const auto& arr = asArray();
        if (arr.empty()) {
            output.append("[]");
            return;
        }
        output.push_back('[');
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (prettyPrint) {
                output.push_back('\n');
                appendIndent(output, indentLevel + 1);
            }
            arr[i].serializeInternal(output, prettyPrint, indentLevel + 1);
            if (i + 1 < arr.size()) {
                output.push_back(',');
            }
        }
        if (prettyPrint) {
            output.push_back('\n');
            appendIndent(output, indentLevel);
        }
        output.push_back(']');
        return;
    }
    if (isObject()) {
        const auto& obj = asObject();
        if (obj.empty()) {
            output.append("{}");
            return;
        }
        output.push_back('{');
        std::size_t index = 0;
        for (const auto& [key, val] : obj) {
            if (prettyPrint) {
                output.push_back('\n');
                appendIndent(output, indentLevel + 1);
            }
            appendEscapedJsonString(output, key);
            output.push_back(':');
            if (prettyPrint) {
                output.push_back(' ');
            }
            val.serializeInternal(output, prettyPrint, indentLevel + 1);
            if (++index < obj.size()) {
                output.push_back(',');
            }
        }
        if (prettyPrint) {
            output.push_back('\n');
            appendIndent(output, indentLevel);
        }
        output.push_back('}');
    }
}

JsonParseResult parseJson(std::string_view inputText) {
    JsonParser parser(inputText);
    return parser.parse();
}

} // namespace human_sim

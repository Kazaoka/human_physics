#pragma once

#include "math/vec3.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace human_sim {

class JsonValue;

using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

class JsonValue {
public:
    using Storage = std::variant<
        std::nullptr_t,
        bool,
        double,
        std::string,
        JsonArray,
        JsonObject>;

    JsonValue() noexcept : storage_(nullptr) {}
    JsonValue(std::nullptr_t) noexcept : storage_(nullptr) {}
    JsonValue(bool value) noexcept : storage_(value) {}
    JsonValue(double value) noexcept : storage_(value) {}
    JsonValue(int value) noexcept : storage_(static_cast<double>(value)) {}
    JsonValue(std::int64_t value) noexcept : storage_(static_cast<double>(value)) {}
    JsonValue(std::uint64_t value) noexcept : storage_(static_cast<double>(value)) {}
    JsonValue(std::string value) noexcept : storage_(std::move(value)) {}
    JsonValue(const char* value) : storage_(std::string(value != nullptr ? value : "")) {}
    JsonValue(JsonArray value) noexcept : storage_(std::move(value)) {}
    JsonValue(JsonObject value) noexcept : storage_(std::move(value)) {}

    [[nodiscard]] bool isNull() const noexcept {
        return std::holds_alternative<std::nullptr_t>(storage_);
    }
    [[nodiscard]] bool isBool() const noexcept {
        return std::holds_alternative<bool>(storage_);
    }
    [[nodiscard]] bool isNumber() const noexcept {
        return std::holds_alternative<double>(storage_);
    }
    [[nodiscard]] bool isString() const noexcept {
        return std::holds_alternative<std::string>(storage_);
    }
    [[nodiscard]] bool isArray() const noexcept {
        return std::holds_alternative<JsonArray>(storage_);
    }
    [[nodiscard]] bool isObject() const noexcept {
        return std::holds_alternative<JsonObject>(storage_);
    }

    [[nodiscard]] bool asBool(bool defaultValue = false) const noexcept;
    [[nodiscard]] double asNumber(double defaultValue = 0.0) const noexcept;
    [[nodiscard]] const std::string& asString() const;
    [[nodiscard]] std::string asStringOr(std::string_view defaultValue) const;
    [[nodiscard]] const JsonArray& asArray() const;
    [[nodiscard]] const JsonObject& asObject() const;

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept;
    [[nodiscard]] bool contains(std::string_view key) const noexcept;

    [[nodiscard]] std::string serialize(bool prettyPrint = false) const;

private:
    void serializeInternal(std::string& output, bool prettyPrint, std::size_t indentLevel) const;

    Storage storage_;
};

struct JsonParseResult {
    bool success{false};
    JsonValue value{};
    std::string errorMessage{};
    std::size_t errorOffset{0};
};

[[nodiscard]] JsonParseResult parseJson(std::string_view inputText);

[[nodiscard]] inline JsonValue vec3ToJson(const math::Vec3& v) {
    return JsonValue(JsonArray{JsonValue(v.x), JsonValue(v.y), JsonValue(v.z)});
}

} // namespace human_sim

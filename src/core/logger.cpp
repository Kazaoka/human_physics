#include "core/logger.hpp"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace human_sim {

bool Logger::openLogFile(const std::string& filePath, bool enableConsoleOutput) {
    std::lock_guard<std::mutex> lock(mutex_);
    enableConsoleOutput_ = enableConsoleOutput;
    if (fileStream_.is_open()) {
        fileStream_.close();
    }
    fileStream_.open(filePath, std::ios::out | std::ios::app);
    return fileStream_.is_open();
}

void Logger::setConsoleOutputEnabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    enableConsoleOutput_ = enabled;
}

void Logger::log(LogLevel level, std::string_view category, std::string_view message) {
    const auto now = std::chrono::system_clock::now();
    const auto nowTimeT = std::chrono::system_clock::to_time_t(now);
    const auto millisecondsPart = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;

    std::tm localTime{};
#if defined(_WIN32)
    localtime_s(&localTime, &nowTimeT);
#else
    localtime_r(&nowTimeT, &localTime);
#endif

    std::ostringstream lineStream;
    lineStream << std::put_time(&localTime, "%Y-%m-%d %H:%M:%S")
               << '.' << std::setfill('0') << std::setw(3) << millisecondsPart.count()
               << " [" << levelToString(level) << "]"
               << " [" << category << "] "
               << message;
    const std::string formattedLine = lineStream.str();

    std::lock_guard<std::mutex> lock(mutex_);
    if (enableConsoleOutput_) {
        if (level == LogLevel::Error || level == LogLevel::Warning) {
            std::cerr << formattedLine << std::endl;
        } else {
            std::cout << formattedLine << std::endl;
        }
    }
    if (fileStream_.is_open()) {
        fileStream_ << formattedLine << '\n';
        fileStream_.flush();
    }
}

void Logger::debug(std::string_view category, std::string_view message) {
    log(LogLevel::Debug, category, message);
}

void Logger::info(std::string_view category, std::string_view message) {
    log(LogLevel::Info, category, message);
}

void Logger::warning(std::string_view category, std::string_view message) {
    log(LogLevel::Warning, category, message);
}

void Logger::error(std::string_view category, std::string_view message) {
    log(LogLevel::Error, category, message);
}

void Logger::logNumericalAnomaly(
    std::string_view componentName,
    std::string_view fieldName,
    double simulationTimeSeconds,
    std::string_view diagnosticDetail) {
    std::ostringstream oss;
    oss << "NUMERICAL ANOMALY DETECTED | component=" << componentName
        << " | field=" << fieldName
        << " | simulationTimeSeconds=" << std::fixed << std::setprecision(6) << simulationTimeSeconds
        << " | detail=" << diagnosticDetail;
    error("NumericalGuard", oss.str());
}

std::string_view Logger::levelToString(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Debug:
            return "DEBUG";
        case LogLevel::Info:
            return "INFO";
        case LogLevel::Warning:
            return "WARN";
        case LogLevel::Error:
            return "ERROR";
    }
    return "UNKNOWN";
}

} // namespace human_sim

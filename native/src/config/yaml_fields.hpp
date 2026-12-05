#pragma once

// Typed YAML field readers for the config loaders added with Issue #26 (the
// distillation section and learning-rate groups). Internal to src/config:
// yaml-cpp is a private dependency of mixbench_core, so no public header may
// mention YAML::Node. Every reader names the section and key in its error.
// experiment_config.cpp keeps its own older copies of these helpers; moving it
// onto this file is a mechanical follow-up left out to avoid colliding with
// parallel edits to that file.

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "mixbench/learning_rate_groups.hpp"
#include "mixbench/method_sections.hpp"

namespace mixbench::yaml_fields {

void reject_unknown_keys(const YAML::Node& section, const std::string& section_name,
                         const std::vector<std::string_view>& known_keys);
YAML::Node require_key(const YAML::Node& section, const std::string& section_name, const char* key_name);

int read_int(const YAML::Node& section, const std::string& section_name, const char* key_name);
double read_double(const YAML::Node& section, const std::string& section_name, const char* key_name);
bool read_bool(const YAML::Node& section, const std::string& section_name, const char* key_name);
std::string read_text(const YAML::Node& section, const std::string& section_name, const char* key_name);

// The optional forms return the fallback when the key is absent.
int read_optional_int(const YAML::Node& section, const std::string& section_name, const char* key_name, int fallback);
double read_optional_double(const YAML::Node& section, const std::string& section_name, const char* key_name,
                            double fallback);
std::string read_optional_text(const YAML::Node& section, const std::string& section_name, const char* key_name,
                               const std::string& fallback);

// An integer >= 0; the optional form returns the fallback when the key is absent.
int read_optional_non_negative_int(const YAML::Node& section, const std::string& section_name, const char* key_name,
                                   int fallback);
// An integer >= 1; the optional form returns the fallback when the key is absent.
int read_positive_int(const YAML::Node& section, const std::string& section_name, const char* key_name);
int read_optional_positive_int(const YAML::Node& section, const std::string& section_name, const char* key_name,
                               int fallback);
// A number in (0, 1], such as an accuracy threshold.
double read_unit_fraction(const YAML::Node& section, const std::string& section_name, const char* key_name);
// A non-empty list of integers >= 1.
std::vector<int> read_positive_int_list(const YAML::Node& section, const std::string& section_name,
                                        const char* key_name);

// A non-empty list of non-empty strings.
std::vector<std::string> read_text_list(const YAML::Node& section, const std::string& section_name,
                                        const char* key_name);

// A `methods` mapping: each child is a method name mapped to its settings, kept as YAML text for the
// method to parse (method_sections.hpp). Shared by the top-level `methods` section and the per-model
// `methods` blocks of the `generation` section, so both follow one rule.
MethodSections read_method_sections(const YAML::Node& methods_node, const std::string& section_name);

// A group's optional `weight_decay` override, >= 0.
std::optional<double> read_optional_weight_decay(const YAML::Node& group_node, const std::string& section_name);

// `name` and `select` of one learning-rate group entry.
ParameterGroupSelection read_group_selection(const YAML::Node& group_node, const std::string& section_name);

// `training.learning_rate_groups`: a non-empty list of {name, select,
// learning_rate_scale}, with unique names and positive scales.
std::vector<ScaledLearningRateGroup> read_scaled_learning_rate_groups(const YAML::Node& groups_node);

}  // namespace mixbench::yaml_fields

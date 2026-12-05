#include "yaml_fields.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace mixbench::yaml_fields {

namespace {

std::string scalar_text(const YAML::Node& key_node) {
  return key_node.IsScalar() ? key_node.Scalar() : "a list or map";
}

[[noreturn]] void fail_type(const std::string& section_name, const char* key_name, const char* expected,
                            const YAML::Node& key_node) {
  throw std::invalid_argument(section_name + " key '" + key_name + "' must be " + expected + ", got '" +
                              scalar_text(key_node) + "'");
}

constexpr std::string_view kScaledGroupKeys[] = {"name", "select", "learning_rate_scale", "weight_decay"};

}  // namespace

void reject_unknown_keys(const YAML::Node& section, const std::string& section_name,
                         const std::vector<std::string_view>& known_keys) {
  if (!section.IsMap()) {
    throw std::invalid_argument(section_name + " must be a mapping");
  }
  for (const auto& key_and_node : section) {
    if (!key_and_node.first.IsScalar()) {
      throw std::invalid_argument("keys in " + section_name + " must be plain names");
    }
    const std::string key_name = key_and_node.first.Scalar();
    if (std::find(known_keys.begin(), known_keys.end(), key_name) == known_keys.end()) {
      throw std::invalid_argument("unknown key '" + key_name + "' in " + section_name);
    }
  }
}

YAML::Node require_key(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = section[key_name];
  if (!key_node) {
    throw std::invalid_argument(std::string("missing required key '") + key_name + "' in " + section_name);
  }
  return key_node;
}

int read_int(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  try {
    return key_node.as<int>();
  } catch (const YAML::Exception&) {
    fail_type(section_name, key_name, "an integer", key_node);
  }
}

double read_double(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  try {
    const double parsed = key_node.as<double>();
    if (!std::isfinite(parsed)) {
      fail_type(section_name, key_name, "a finite number", key_node);
    }
    return parsed;
  } catch (const YAML::Exception&) {
    fail_type(section_name, key_name, "a number", key_node);
  }
}

bool read_bool(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  try {
    return key_node.as<bool>();
  } catch (const YAML::Exception&) {
    fail_type(section_name, key_name, "true or false", key_node);
  }
}

std::string read_text(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  if (!key_node.IsScalar()) {
    fail_type(section_name, key_name, "text", key_node);
  }
  return key_node.Scalar();
}

int read_optional_int(const YAML::Node& section, const std::string& section_name, const char* key_name, int fallback) {
  return section[key_name] ? read_int(section, section_name, key_name) : fallback;
}

double read_optional_double(const YAML::Node& section, const std::string& section_name, const char* key_name,
                            double fallback) {
  return section[key_name] ? read_double(section, section_name, key_name) : fallback;
}

std::string read_optional_text(const YAML::Node& section, const std::string& section_name, const char* key_name,
                               const std::string& fallback) {
  return section[key_name] ? read_text(section, section_name, key_name) : fallback;
}

int read_optional_non_negative_int(const YAML::Node& section, const std::string& section_name, const char* key_name,
                                   int fallback) {
  if (!section[key_name]) {
    return fallback;
  }
  const int configured_count = read_int(section, section_name, key_name);
  if (configured_count < 0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be non-negative, got " +
                                std::to_string(configured_count));
  }
  return configured_count;
}

int read_positive_int(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const int configured_count = read_int(section, section_name, key_name);
  if (configured_count < 1) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be positive, got " +
                                std::to_string(configured_count));
  }
  return configured_count;
}

int read_optional_positive_int(const YAML::Node& section, const std::string& section_name, const char* key_name,
                               int fallback) {
  return section[key_name] ? read_positive_int(section, section_name, key_name) : fallback;
}

double read_unit_fraction(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const double configured_fraction = read_double(section, section_name, key_name);
  if (!(configured_fraction > 0.0) || configured_fraction > 1.0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be in (0, 1]");
  }
  return configured_fraction;
}

std::vector<int> read_positive_int_list(const YAML::Node& section, const std::string& section_name,
                                        const char* key_name) {
  const YAML::Node list_node = require_key(section, section_name, key_name);
  if (!list_node.IsSequence() || list_node.size() == 0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be a non-empty list");
  }
  std::vector<int> configured_counts;
  for (const YAML::Node& entry : list_node) {
    try {
      configured_counts.push_back(entry.as<int>());
    } catch (const YAML::Exception&) {
      throw std::invalid_argument(section_name + " key '" + key_name + "' must list integers");
    }
    if (configured_counts.back() < 1) {
      throw std::invalid_argument(section_name + " key '" + key_name + "' must list positive integers");
    }
  }
  return configured_counts;
}

std::vector<std::string> read_text_list(const YAML::Node& section, const std::string& section_name,
                                        const char* key_name) {
  const YAML::Node list_node = require_key(section, section_name, key_name);
  if (!list_node.IsSequence() || list_node.size() == 0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be a non-empty list");
  }
  std::vector<std::string> entries;
  for (const YAML::Node& entry : list_node) {
    if (!entry.IsScalar() || entry.Scalar().empty()) {
      throw std::invalid_argument(section_name + " key '" + key_name + "' must list non-empty names");
    }
    entries.push_back(entry.Scalar());
  }
  return entries;
}

MethodSections read_method_sections(const YAML::Node& methods_node, const std::string& section_name) {
  if (!methods_node.IsMap()) {
    throw std::invalid_argument(section_name + " must be a mapping of method names to settings");
  }
  MethodSections method_sections;
  for (const auto& name_and_section : methods_node) {
    if (!name_and_section.first.IsScalar() || !name_and_section.second.IsMap()) {
      throw std::invalid_argument("each entry under " + section_name +
                                  " must be a name mapped to that method's settings");
    }
    method_sections.emplace(name_and_section.first.Scalar(), YAML::Dump(name_and_section.second));
  }
  return method_sections;
}

std::optional<double> read_optional_weight_decay(const YAML::Node& group_node, const std::string& section_name) {
  if (!group_node["weight_decay"]) {
    return std::nullopt;
  }
  const double weight_decay = read_double(group_node, section_name, "weight_decay");
  if (!(weight_decay >= 0.0)) {
    throw std::invalid_argument(section_name + " weight_decay must be >= 0");
  }
  return weight_decay;
}

ParameterGroupSelection read_group_selection(const YAML::Node& group_node, const std::string& section_name) {
  ParameterGroupSelection selection;
  selection.group_name = read_text(group_node, section_name, "name");
  if (selection.group_name.empty()) {
    throw std::invalid_argument(section_name + " needs a non-empty name");
  }
  selection.selectors = read_text_list(group_node, section_name + " '" + selection.group_name + "'", "select");
  return selection;
}

std::vector<ScaledLearningRateGroup> read_scaled_learning_rate_groups(const YAML::Node& groups_node) {
  if (!groups_node.IsSequence() || groups_node.size() == 0) {
    throw std::invalid_argument("training learning_rate_groups must be a non-empty list");
  }
  std::vector<ScaledLearningRateGroup> groups;
  std::set<std::string> group_names;
  for (const YAML::Node& group_node : groups_node) {
    const std::string section_name = "training learning-rate group";
    reject_unknown_keys(group_node, section_name, {std::begin(kScaledGroupKeys), std::end(kScaledGroupKeys)});
    ScaledLearningRateGroup group;
    group.selection = read_group_selection(group_node, section_name);
    group.learning_rate_scale = read_double(group_node, section_name, "learning_rate_scale");
    group.weight_decay = read_optional_weight_decay(group_node, section_name);
    if (!(group.learning_rate_scale > 0.0) || !group_names.insert(group.selection.group_name).second) {
      throw std::invalid_argument("learning-rate group '" + group.selection.group_name +
                                  "' needs a unique name and a positive learning_rate_scale");
    }
    groups.push_back(group);
  }
  return groups;
}

}  // namespace mixbench::yaml_fields

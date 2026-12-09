#include "probe_section.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mixbench/induction_probe.hpp"
#include "mixbench/mqar_probe.hpp"
#include "yaml_fields.hpp"

namespace mixbench {

namespace {

using namespace yaml_fields;

// GPT-2 small's position table. A probe sequence longer than the model's
// context fails in the forward pass; checking at load stops a typo such as a
// 5110-token repeat before an hour of other probes has run.
constexpr int kDefaultProbeContextLength = 1024;
constexpr int kGpt2EndOfTextTokenId = 50256;

const std::vector<std::string_view> kSuiteKeys = {"mixer",     "checkpoint_path", "seed",         "output_directory",
                                                  "induction", "mqar",            "position_loss", "context_length"};
const std::vector<std::string_view> kInductionKeys = {"sequence_count", "repeat_lengths", "micro_batch",
                                                      "bos_token_id", "negative_control"};
const std::vector<std::string_view> kInductionControlKeys = {"passing_repeat_length", "failing_repeat_length",
                                                             "top1_threshold"};
const std::vector<std::string_view> kMqarKeys = {"pair_counts",   "max_queries",           "sequence_count",
                                                 "micro_batch",   "bos_token_id",          "informative_pair_count",
                                                 "informative_accuracy_floor"};
const std::vector<std::string_view> kPositionLossKeys = {"split", "block_count", "micro_batch", "bucket_edges",
                                                         "references"};
const std::vector<std::string_view> kReferenceKeys = {"label", "checkpoint_path"};

bool contains_length(const std::vector<int>& lengths, int length) {
  return std::find(lengths.begin(), lengths.end(), length) != lengths.end();
}

InductionControlConfig read_induction_control(const YAML::Node& control_node, const std::vector<int>& repeat_lengths) {
  const std::string section_name = "probes.induction.negative_control";
  reject_unknown_keys(control_node, section_name, kInductionControlKeys);
  InductionControlConfig control;
  control.passing_repeat_length = read_positive_int(control_node, section_name, "passing_repeat_length");
  control.failing_repeat_length = read_positive_int(control_node, section_name, "failing_repeat_length");
  control.top1_threshold = read_unit_fraction(control_node, section_name, "top1_threshold");
  if (!contains_length(repeat_lengths, control.passing_repeat_length) ||
      !contains_length(repeat_lengths, control.failing_repeat_length)) {
    throw std::invalid_argument(section_name + " lengths must both appear in probes.induction.repeat_lengths");
  }
  return control;
}

void require_induction_lengths_fit(const std::vector<int>& repeat_lengths, int context_length) {
  for (const int repeat_length : repeat_lengths) {
    // Two copies of a one-token string have no second-copy token left once the first is excluded.
    if (repeat_length < 2) {
      throw std::invalid_argument("probes.induction repeat_lengths must all be at least 2, got " +
                                  std::to_string(repeat_length));
    }
    if (induction_sequence_length(repeat_length) > context_length) {
      throw std::invalid_argument("probes.induction repeat length " + std::to_string(repeat_length) + " makes " +
                                  std::to_string(induction_sequence_length(repeat_length)) +
                                  "-token sequences, longer than context_length " + std::to_string(context_length));
    }
  }
}

InductionProbeConfig read_induction(const YAML::Node& section, int context_length) {
  const std::string section_name = "probes.induction";
  reject_unknown_keys(section, section_name, kInductionKeys);
  InductionProbeConfig induction;
  induction.sequence_count = read_positive_int(section, section_name, "sequence_count");
  induction.repeat_lengths = read_positive_int_list(section, section_name, "repeat_lengths");
  induction.micro_batch = read_positive_int(section, section_name, "micro_batch");
  induction.bos_token_id = read_optional_positive_int(section, section_name, "bos_token_id", kGpt2EndOfTextTokenId);
  require_induction_lengths_fit(induction.repeat_lengths, context_length);
  if (section["negative_control"]) {
    induction.control = read_induction_control(section["negative_control"], induction.repeat_lengths);
  }
  return induction;
}

void require_mqar_lengths_fit(const MqarProbeConfig& mqar, int context_length) {
  for (const int pair_count : mqar.pair_counts) {
    const int sequence_length = mqar_sequence_length(pair_count, mqar.max_queries);
    if (sequence_length > context_length) {
      throw std::invalid_argument("probes.mqar " + std::to_string(pair_count) + " pairs make " +
                                  std::to_string(sequence_length) + "-token sequences, longer than context_length " +
                                  std::to_string(context_length));
    }
  }
}

MqarProbeConfig read_mqar(const YAML::Node& section, int context_length) {
  const std::string section_name = "probes.mqar";
  reject_unknown_keys(section, section_name, kMqarKeys);
  MqarProbeConfig mqar;
  mqar.pair_counts = read_positive_int_list(section, section_name, "pair_counts");
  mqar.max_queries = read_positive_int(section, section_name, "max_queries");
  mqar.sequence_count = read_positive_int(section, section_name, "sequence_count");
  mqar.micro_batch = read_positive_int(section, section_name, "micro_batch");
  mqar.bos_token_id = read_optional_positive_int(section, section_name, "bos_token_id", kGpt2EndOfTextTokenId);
  mqar.informative_pair_count = read_positive_int(section, section_name, "informative_pair_count");
  mqar.informative_accuracy_floor = read_unit_fraction(section, section_name, "informative_accuracy_floor");
  if (!contains_length(mqar.pair_counts, mqar.informative_pair_count)) {
    throw std::invalid_argument(section_name + " informative_pair_count must appear in pair_counts");
  }
  require_mqar_lengths_fit(mqar, context_length);
  return mqar;
}

std::vector<ReferenceModelConfig> read_references(const YAML::Node& section, const std::string& section_name) {
  std::vector<ReferenceModelConfig> references;
  if (!section["references"]) {
    return references;
  }
  if (!section["references"].IsSequence()) {
    throw std::invalid_argument(section_name + " references must be a list");
  }
  const std::string reference_section_name = section_name + ".references entry";
  for (const YAML::Node& reference_node : section["references"]) {
    reject_unknown_keys(reference_node, reference_section_name, kReferenceKeys);
    ReferenceModelConfig reference;
    reference.label = read_text(reference_node, reference_section_name, "label");
    reference.checkpoint_path = read_text(reference_node, reference_section_name, "checkpoint_path");
    if (reference.label.empty()) {
      throw std::invalid_argument(reference_section_name + " needs a non-empty label");
    }
    references.push_back(reference);
  }
  return references;
}

PositionLossProbeConfig read_position_loss(const YAML::Node& section) {
  const std::string section_name = "probes.position_loss";
  reject_unknown_keys(section, section_name, kPositionLossKeys);
  PositionLossProbeConfig position_loss;
  position_loss.split = read_text(section, section_name, "split");
  if (position_loss.split != "train" && position_loss.split != "validation" && position_loss.split != "test") {
    throw std::invalid_argument(section_name + " split must be train, validation, or test, got '" +
                                position_loss.split + "'");
  }
  position_loss.block_count = read_positive_int(section, section_name, "block_count");
  position_loss.micro_batch = read_positive_int(section, section_name, "micro_batch");
  position_loss.bucket_edges = read_positive_int_list(section, section_name, "bucket_edges");
  if (std::adjacent_find(position_loss.bucket_edges.begin(), position_loss.bucket_edges.end(),
                         std::greater_equal<int>()) != position_loss.bucket_edges.end()) {
    throw std::invalid_argument(section_name + " bucket_edges must be strictly increasing");
  }
  position_loss.references = read_references(section, section_name);
  return position_loss;
}

void read_subject(const YAML::Node& section, ProbeSuiteConfig& suite) {
  suite.mixer_name = read_text(section, "probes", "mixer");
  suite.checkpoint_path = read_text(section, "probes", "checkpoint_path");
  suite.output_directory = read_text(section, "probes", "output_directory");
  suite.seed = read_optional_non_negative_int(section, "probes", "seed", 1);
  suite.context_length = read_optional_positive_int(section, "probes", "context_length", kDefaultProbeContextLength);
  if (suite.mixer_name.empty() || suite.output_directory.empty()) {
    throw std::invalid_argument("probes mixer and output_directory must be non-empty");
  }
}

}  // namespace

ProbeSuiteConfig read_probe_suite_section(const YAML::Node& section) {
  reject_unknown_keys(section, "probes", kSuiteKeys);
  ProbeSuiteConfig suite;
  read_subject(section, suite);
  if (section["induction"]) {
    suite.induction = read_induction(section["induction"], suite.context_length);
  }
  if (section["mqar"]) {
    suite.mqar = read_mqar(section["mqar"], suite.context_length);
  }
  if (section["position_loss"]) {
    suite.position_loss = read_position_loss(section["position_loss"]);
  }
  if (!suite.induction && !suite.mqar && !suite.position_loss) {
    throw std::invalid_argument("probes needs at least one of induction, mqar or position_loss");
  }
  return suite;
}

}  // namespace mixbench

/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <string>

namespace facebook::velox::fb_dpp {

/// Registers the Velox vector function
///   seq_merge(windows ROW(ARRAY(VARBINARY), ...), logged ROW(ARRAY, ...),
///             config VARCHAR[, query_time BIGINT]) -> the type of 'logged'
/// that merges the Sequence Storage histories of several sequences with the
/// logged sequences in one call, see SequenceMerger. Each field of 'windows'
/// has the Sequence Storage values of one sequence, newest first. 'logged' has
/// one array per logged trait. 'config' is a constant, see
/// SequenceMergeConfig::parse(). 'query_time' is the query time of each row in
/// seconds, which a config with history windows needs. The logged arrays and
/// query times are used in place when they are device data from a Wave scan,
/// e.g. fields of a scan column after a join. The merged arrays are in
/// unified memory that the host can read, or with "device_result" in device
/// memory, for a consumer on the device such as another seq_merge or Wave.
/// Fields of 'logged' that the config does not merge are passed through.
void registerSequenceMergeFunction(const std::string& name);

/// Makes 'name' usable as the config argument of seq_merge in place of the
/// JSON object 'json'. A short name keeps long JSON constants out of plans
/// with many calls.
void registerSequenceMergeConfig(const std::string& name, std::string json);

} // namespace facebook::velox::fb_dpp

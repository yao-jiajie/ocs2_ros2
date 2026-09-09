/******************************************************************************
Copyright (c) 2020, Farbod Farshidian. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

 * Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ******************************************************************************/

#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_core/control/ControllerBase.h>
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_mobile_manipulator/JointVelocityCommandFilter.h>
#include <ocs2_mobile_manipulator/dynamics/PlanarBaseIntegration.h>
#include <ocs2_mobile_manipulator/reference/SimulationTarget.h>
#include <ocs2_mobile_manipulator_ros/MobileManipulatorDummyVisualization.h>
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_mpc/MrtObserver.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Dummy_Loop.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Interface.h>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <boost/property_tree/info_parser.hpp>

#include "rclcpp/rclcpp.hpp"

using namespace ocs2;
using namespace mobile_manipulator;

namespace {

class CommandFilteredDummyLoop final : public MRT_ROS_Dummy_Loop
{
public:
    CommandFilteredDummyLoop(MRT_ROS_Interface& mrt, scalar_t mrtDesiredFrequency,
                             scalar_t mpcDesiredFrequency, JointInputLimits limits,
                             vector_t armAccelerationLimits, vector_t baseAccelerationLimits,
                             const SystemObservation& initial,
                             rclcpp::Logger logger)
        : MRT_ROS_Dummy_Loop(mrt, mrtDesiredFrequency, mpcDesiredFrequency),
          armStateOffset_(limits.armStateOffset),
          armInputOffset_(limits.armInputOffset),
          armDimension_(armAccelerationLimits.size()),
          planarBase_(limits.armStateOffset == 3 && limits.armInputOffset == 2),
          filter_(std::move(limits), std::move(armAccelerationLimits),
                  std::move(baseAccelerationLimits)),
          previousObservation_(initial), previousApplied_(initial.input),
          commandPeriod_(1.0 / mrtDesiredFrequency), logger_(std::move(logger)) {}

protected:
    void modifyObservation(SystemObservation& observation) override
    {
        const auto filtered = filter_.filter(previousObservation_.state, observation.input,
                                             previousApplied_, commandPeriod_);
        if (!filtered) {
            observation.input.setZero(previousApplied_.size());
            updateBaseState(observation);
            observation.state.segment(armStateOffset_, armDimension_) =
                previousObservation_.state.segment(armStateOffset_, armDimension_);
            previousApplied_.setZero();
            if (!filterFailureReported_) {
                RCLCPP_ERROR(logger_,
                    "No feasible acceleration-limited command; base and articulated state are held.");
                filterFailureReported_ = true;
            }
        } else {
            observation.input = *filtered;
            updateBaseState(observation);
            observation.state.segment(armStateOffset_, armDimension_) =
                previousObservation_.state.segment(armStateOffset_, armDimension_) +
                commandPeriod_ * observation.input.segment(armInputOffset_, armDimension_);
            previousApplied_ = observation.input;
        }
        previousObservation_ = observation;
    }

private:
    void updateBaseState(SystemObservation& observation) const
    {
        if (!planarBase_) {
            return;
        }
        observation.state.head<3>() = integratePlanarBasePose(
            previousObservation_.state.head<3>(), observation.input.head<2>(), commandPeriod_);
    }

    Eigen::Index armStateOffset_;
    Eigen::Index armInputOffset_;
    Eigen::Index armDimension_;
    bool planarBase_;
    JointVelocityCommandFilter filter_;
    SystemObservation previousObservation_;
    vector_t previousApplied_;
    scalar_t commandPeriod_;
    rclcpp::Logger logger_;
    bool filterFailureReported_ = false;
};

class InputLimitedController final : public ControllerBase
{
public:
    InputLimitedController(std::unique_ptr<ControllerBase> controller,
                           vector_t lowerBound, vector_t upperBound)
        : controller_(std::move(controller)),
          lowerBound_(std::move(lowerBound)), upperBound_(std::move(upperBound))
    {
        if (!controller_) {
            throw std::invalid_argument("InputLimitedController requires a controller.");
        }
    }

    vector_t computeInput(scalar_t time, const vector_t& state) override
    {
        vector_t input = controller_->computeInput(time, state);
        const Eigen::Index limitedDimension = std::min(
            input.size(), std::min(lowerBound_.size(), upperBound_.size()));
        input.head(limitedDimension) = input.head(limitedDimension)
            .cwiseMax(lowerBound_.head(limitedDimension))
            .cwiseMin(upperBound_.head(limitedDimension));
        return input;
    }

    void concatenate(const ControllerBase* other, int index, int length) override
    {
        const auto* limitedOther = dynamic_cast<const InputLimitedController*>(other);
        controller_->concatenate(limitedOther ? limitedOther->controller_.get() : other,
                                 index, length);
    }

    int size() const override { return controller_->size(); }
    ControllerType getType() const override { return controller_->getType(); }
    void clear() override { controller_->clear(); }
    bool empty() const override { return controller_->empty(); }
    InputLimitedController* clone() const override
    {
        return new InputLimitedController(
            std::unique_ptr<ControllerBase>(controller_->clone()), lowerBound_, upperBound_);
    }
    void display() const override { controller_->display(); }
    scalar_array_t controllerEventTimes() const override
    {
        return controller_->controllerEventTimes();
    }
    void flatten(const scalar_array_t& timeArray,
                 const std::vector<std::vector<float>*>& flatArray) const override
    {
        controller_->flatten(timeArray, flatArray);
    }

private:
    std::unique_ptr<ControllerBase> controller_;
    vector_t lowerBound_;
    vector_t upperBound_;
};

class InputLimitMrtObserver final : public MrtObserver
{
public:
    InputLimitMrtObserver(vector_t lowerBound, vector_t upperBound)
        : lowerBound_(std::move(lowerBound)), upperBound_(std::move(upperBound)) {}

    void modifyActiveSolution(const CommandData&, PrimalSolution& solution) override
    {
        apply(solution);
    }

    void modifyBufferedSolution(const CommandData&, PrimalSolution& solution) override
    {
        apply(solution);
    }

private:
    void apply(PrimalSolution& solution) const
    {
        for (auto& input : solution.inputTrajectory_) {
            const Eigen::Index limitedDimension = std::min(
                input.size(), std::min(lowerBound_.size(), upperBound_.size()));
            input.head(limitedDimension) = input.head(limitedDimension)
                .cwiseMax(lowerBound_.head(limitedDimension))
                .cwiseMin(upperBound_.head(limitedDimension));
        }
        if (solution.controllerPtr_ &&
            dynamic_cast<InputLimitedController*>(solution.controllerPtr_.get()) == nullptr) {
            solution.controllerPtr_ = std::make_unique<InputLimitedController>(
                std::move(solution.controllerPtr_), lowerBound_, upperBound_);
        }
    }

    vector_t lowerBound_;
    vector_t upperBound_;
};

std::string timestampForFileName()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm localTime{};
    localtime_r(&time, &localTime);
    std::ostringstream stream;
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    stream << std::put_time(&localTime, "%Y%m%d_%H%M%S")
           << '_' << std::setfill('0') << std::setw(3) << milliseconds.count();
    return stream.str();
}

class NullStreamBuffer final : public std::streambuf
{
protected:
    int overflow(int character) override
    {
        return traits_type::not_eof(character);
    }
};

class ScopedCoutSilencer final
{
public:
    ScopedCoutSilencer() : originalBuffer_(std::cout.rdbuf(&nullBuffer_)) {}
    ~ScopedCoutSilencer() { std::cout.rdbuf(originalBuffer_); }

    ScopedCoutSilencer(const ScopedCoutSilencer&) = delete;
    ScopedCoutSilencer& operator=(const ScopedCoutSilencer&) = delete;

private:
    NullStreamBuffer nullBuffer_;
    std::streambuf* originalBuffer_;
};

class MobileManipulatorDataLogger final : public DummyObserver
{
public:
    MobileManipulatorDataLogger(const std::filesystem::path& logDirectory,
                                size_t stateDim, size_t inputDim, size_t targetDim,
                                rclcpp::Logger logger)
        : stateDim_(stateDim), inputDim_(inputDim), targetDim_(targetDim),
          logger_(std::move(logger))
    {
        std::error_code error;
        std::filesystem::create_directories(logDirectory, error);
        if (error) {
            RCLCPP_WARN(logger_, "Runtime data logging disabled: cannot create %s: %s",
                        logDirectory.c_str(), error.message().c_str());
            return;
        }
        logFile_ = logDirectory / ("trajectory_" + timestampForFileName() + ".csv");
        stream_.open(logFile_);
        if (!stream_) {
            RCLCPP_WARN(logger_, "Runtime data logging disabled: cannot open %s",
                        logFile_.c_str());
            return;
        }
        enabled_ = true;
        stream_ << std::setprecision(17);
        stream_ << "time,mode";
        appendColumnNames("state", stateDim_);
        appendColumnNames("input", inputDim_);
        appendColumnNames("raw_policy_input", inputDim_);
        appendColumnNames("target", targetDim_);
        appendColumnNames("planned_terminal_state", stateDim_);
        stream_ << '\n';
        stream_.flush();
        RCLCPP_INFO(logger_, "Runtime data log: %s", logFile_.c_str());
    }

    ~MobileManipulatorDataLogger() override
    {
        if (!enabled_) {
            return;
        }
        stream_.flush();
        RCLCPP_INFO(logger_, "Runtime data log complete: %s (%zu samples)",
                    logFile_.c_str(), sampleCount_);
    }

    void update(const SystemObservation& observation,
                const PrimalSolution& primalSolution,
                const CommandData& command) override
    {
        if (!enabled_) {
            return;
        }
        stream_ << observation.time << ',' << observation.mode;
        appendVector(observation.state, stateDim_);
        appendVector(observation.input, inputDim_);
        const auto* guarded = dynamic_cast<const JointInputLimitedController*>(primalSolution.controllerPtr_.get());
        if (guarded) appendVector(guarded->rawInput(observation.time, observation.state), inputDim_);
        else appendMissing(inputDim_);

        if (!command.mpcTargetTrajectories_.empty()) {
            appendVector(command.mpcTargetTrajectories_.stateTrajectory.back(), targetDim_);
        } else {
            appendMissing(targetDim_);
        }

        if (!primalSolution.stateTrajectory_.empty()) {
            appendVector(primalSolution.stateTrajectory_.back(), stateDim_);
        } else {
            appendMissing(stateDim_);
        }
        stream_ << '\n';

        ++sampleCount_;
        if (sampleCount_ % 100 == 0) {
            stream_.flush();
        }
    }

private:
    void appendColumnNames(const std::string& prefix, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            stream_ << ',' << prefix << '_' << i;
        }
    }

    void appendVector(const vector_t& vector, size_t expectedSize)
    {
        for (size_t i = 0; i < expectedSize; ++i) {
            if (i < static_cast<size_t>(vector.size())) {
                stream_ << ',' << vector(static_cast<Eigen::Index>(i));
            } else {
                stream_ << ",nan";
            }
        }
    }

    void appendMissing(size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            stream_ << ",nan";
        }
    }

    size_t stateDim_;
    size_t inputDim_;
    size_t targetDim_;
    rclcpp::Logger logger_;
    std::filesystem::path logFile_;
    std::ofstream stream_;
    bool enabled_ = false;
    size_t sampleCount_ = 0;
};

}  // namespace

int main(int argc, char** argv)
{
    const std::string robotName = "mobile_manipulator";

    // Initialize ros node
    rclcpp::init(argc, argv);
    rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
        robotName + "_mrt",
        rclcpp::NodeOptions()
        .allow_undeclared_parameters(true)
        .automatically_declare_parameters_from_overrides(true));
    // Get node parameters
    std::string taskFile = node->get_parameter("taskFile").as_string();
    std::string libFolder = node->get_parameter("libFolder").as_string();
    std::string urdfFile = node->get_parameter("urdfFile").as_string();
    const bool enableDataLogging =
        node->get_parameter_or("enableDataLogging", false);
    const std::string logDirectory = node->get_parameter_or(
        "logDirectory", std::string("/tmp/ocs2_mobile_manipulator"));
    const bool verboseLoopOutput =
        node->get_parameter_or("verboseLoopOutput", false);
    std::cerr << "Loading task file: " << taskFile << std::endl;
    std::cerr << "Loading library folder: " << libFolder << std::endl;
    std::cerr << "Loading urdf file: " << urdfFile << std::endl;
    // Robot Interface
    MobileManipulatorInterface interface(taskFile, libFolder, urdfFile);

    // MRT
    MRT_ROS_Interface mrt(robotName);
    mrt.initRollout(&interface.getRollout());
    boost::property_tree::ptree taskTree;
    boost::property_tree::read_info(taskFile, taskTree);
    if (interface.getRobotTaskConfig().armMotion.activate) {
        mrt.addMrtObserver(std::make_shared<JointInputLimitMrtObserver>(interface.getExecutionInputLimits()));
        RCLCPP_INFO(node->get_logger(), "Executed base/arm velocity and arm position boundary limits enabled.");
    } else if (taskTree.get<bool>("baseInputLimits.activate", false)) {
        vector_t lowerBound = vector_t::Zero(2);
        vector_t upperBound = vector_t::Zero(2);
        const std::string modelName = modelTypeEnumToString(
            interface.getManipulatorModelInfo().manipulatorModelType);
        loadData::loadEigenMatrix(
            taskFile, "jointVelocityLimits.lowerBound.base." + modelName, lowerBound);
        loadData::loadEigenMatrix(
            taskFile, "jointVelocityLimits.upperBound.base." + modelName, upperBound);
        mrt.addMrtObserver(std::make_shared<InputLimitMrtObserver>(lowerBound, upperBound));
        RCLCPP_INFO(node->get_logger(),
                    "Strict executed base-input limits enabled: lower=[%.3f %.3f], upper=[%.3f %.3f]",
                    lowerBound(0), lowerBound(1), upperBound(0), upperBound(1));
    }
    mrt.launchNodes(node);

    // Visualization
    auto dummyVisualization =
        std::make_shared<MobileManipulatorDummyVisualization>(
            node, interface);

    // Dummy MRT
    SystemObservation initObservation;
    initObservation.state = interface.getInitialState();
    initObservation.input.setZero(interface.getManipulatorModelInfo().inputDim);
    initObservation.time = 0.0;

    if (interface.isDualArm() && interface.getRobotTaskConfig().armMotion.activate) {
        const auto& limits = interface.getExecutionInputLimits();
        const auto& names = interface.getManipulatorModelInfo().dofNames;
        for (Eigen::Index joint = 0; joint < limits.lowerPosition.size(); ++joint) {
            const scalar_t position = initObservation.state(limits.armStateOffset + joint);
            if (!std::isfinite(position) || position < limits.lowerPosition(joint) ||
                position > limits.upperPosition(joint)) {
                throw std::invalid_argument("Initial simulation joint outside execution bounds: " + names.at(joint));
            }
        }
    }

    std::unique_ptr<MRT_ROS_Dummy_Loop> dummy;
    if (interface.getRobotTaskConfig().armMotion.activate) {
        const auto& config = interface.getRobotTaskConfig();
        vector_t baseAccelerationLimits;
        if (config.layout.hasPlanarBase()) {
            baseAccelerationLimits.resize(2);
            baseAccelerationLimits << config.baseMotion.linearAcceleration,
                config.baseMotion.angularAcceleration;
        }
        dummy = std::make_unique<CommandFilteredDummyLoop>(
            mrt, interface.mpcSettings().mrtDesiredFrequency_,
            interface.mpcSettings().mpcDesiredFrequency_,
            interface.getExecutionInputLimits(),
            vector_t::Constant(interface.getManipulatorModelInfo().armDim,
                               interface.getRobotTaskConfig().armMotion.referenceAcceleration),
            baseAccelerationLimits,
            initObservation, node->get_logger());
        if (baseAccelerationLimits.size() != 0) {
            RCLCPP_INFO(node->get_logger(),
                        "Command-period acceleration filter enabled: base=[%.3f m/s^2 %.3f rad/s^2], arm=%.3f rad/s^2.",
                        baseAccelerationLimits(0), baseAccelerationLimits(1),
                        config.armMotion.referenceAcceleration);
        } else {
            RCLCPP_INFO(node->get_logger(), "Command-period articulated acceleration filter enabled: %.3f rad/s^2.",
                        config.armMotion.referenceAcceleration);
        }
    } else {
        dummy = std::make_unique<MRT_ROS_Dummy_Loop>(
            mrt, interface.mpcSettings().mrtDesiredFrequency_,
            interface.mpcSettings().mpcDesiredFrequency_);
    }
    std::vector<std::shared_ptr<DummyObserver>> observers{dummyVisualization};
    std::shared_ptr<MobileManipulatorDataLogger> dataLogger;
    if (enableDataLogging) {
        const size_t targetDim = interface.isDualArm() ? 14 : 7;
        dataLogger = std::make_shared<MobileManipulatorDataLogger>(
            logDirectory,
            interface.getManipulatorModelInfo().stateDim,
            interface.getManipulatorModelInfo().inputDim,
            targetDim,
            node->get_logger());
        observers.emplace_back(dataLogger);
    } else {
        RCLCPP_INFO(node->get_logger(), "Runtime data logging is disabled.");
    }
    dummy->subscribeObservers(observers);

    // initial command
    vector_t initTarget;
    if (interface.isDualArm())
    {
        initTarget.resize(14);
        const auto dualTargets = mobile_manipulator::loadDualArmSimulationTargets(taskFile);
        if (dualTargets) {
            for (size_t hand = 0; hand < dualTargets->size(); ++hand) {
                const auto& target = dualTargets->at(hand);
                initTarget.segment<3>(7 * hand) = target.position;
                initTarget.segment<4>(7 * hand + 3) = target.orientation.coeffs();
                RCLCPP_INFO(node->get_logger(),
                    "simulation_dual_ee_target hand=%zu frame_id=%s position=[%.12f %.12f %.12f] "
                    "quaternion=[%.12f %.12f %.12f %.12f] source=dummy_mrt",
                    hand, target.frameId.c_str(), target.position.x(), target.position.y(), target.position.z(),
                    target.orientation.x(), target.orientation.y(), target.orientation.z(), target.orientation.w());
            }
        } else {
            initTarget.head(3) << 0.0, 0.5, 1.0;
            initTarget.segment(3, 4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
            initTarget.segment(7, 3) << 0.0, -0.5, 1.0;
            initTarget.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
        }
    }
    else
    {
        initTarget.resize(7);
        if (interface.getRobotTaskConfig().phaseManagementActive())
        {
            const auto simulationTarget =
                mobile_manipulator::loadSimulationTarget(taskFile);
            if (!simulationTarget) {
                throw std::runtime_error(
                    "Phase management is active but simulation EE target is invalid.");
            }
            initTarget.head(3) = simulationTarget->position;
            initTarget.tail(4) = simulationTarget->orientation.coeffs();
            RCLCPP_INFO(node->get_logger(),
                        "simulation_ee_target mode=%s frame_id=%s "
                        "target_position=[%.12f %.12f %.12f] "
                        "target_quaternion=[%.12f %.12f %.12f %.12f] source=dummy_mrt",
                        simulationTarget->placementMode.c_str(), simulationTarget->frameId.c_str(),
                        simulationTarget->position.x(), simulationTarget->position.y(),
                        simulationTarget->position.z(), simulationTarget->orientation.x(),
                        simulationTarget->orientation.y(), simulationTarget->orientation.z(),
                        simulationTarget->orientation.w());
        }
        else
        {
            initTarget.head(3) << 1, 0, 1;
            initTarget.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
        }
    }
    const vector_t zeroInput =
        vector_t::Zero(interface.getManipulatorModelInfo().inputDim);
    const TargetTrajectories initTargetTrajectories({initObservation.time},
                                                    {initTarget}, {zeroInput});

    // Run dummy (loops while ros is ok)
    if (verboseLoopOutput) {
        dummy->run(initObservation, initTargetTrajectories);
    } else {
        ScopedCoutSilencer silenceLoopOutput;
        dummy->run(initObservation, initTargetTrajectories);
    }

    // Successful exit
    return 0;
}

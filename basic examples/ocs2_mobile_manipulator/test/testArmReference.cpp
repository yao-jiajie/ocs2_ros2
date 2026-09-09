#include <gtest/gtest.h>
#include <limits>
#include <ocs2_robotic_assets/package_path.h>
#include <ocs2_core/control/FeedforwardController.h>
#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematics.h>
#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPreComputation.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/constraint/EndEffectorConstraint.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"
#include "ocs2_mobile_manipulator/package_path.h"

namespace ocs2::mobile_manipulator {
class ArmReferenceTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    interface=std::make_unique<MobileManipulatorInterface>(getPath()+"/config/ridgeback_ur5/task.info",
        "/tmp/ocs2_arm_reference_unit_codegen",ocs2::robotic_assets::getPath()+
        "/resources/mobile_manipulator/ridgeback_ur5/urdf/ridgeback_ur5.urdf");
    config=std::make_shared<RobotTaskConfig>(interface->getRobotTaskConfig());
    planner=std::make_shared<ArmReferencePlanner>(interface->getPinocchioInterface(),config);
  }
  static void TearDownTestSuite() {planner.reset();config.reset();interface.reset();}
  inline static std::unique_ptr<MobileManipulatorInterface> interface;
  inline static std::shared_ptr<const RobotTaskConfig> config;
  inline static std::shared_ptr<ArmReferencePlanner> planner;
};

TEST_F(ArmReferenceTest, JointAndEeReferencesAgreeAndPreserveInitialVelocity) {
  vector_t x=interface->getInitialState();x.tail<6>()=config->readyPosture;
  vector_t goal=config->readyPosture;goal(0)+=0.8;goal(3)+=0.6;
  vector_t velocity=vector_t::Zero(6);velocity(0)=0.1;
  auto path=planner->plan(10.0,x,velocity,goal,x.head<3>(),true);
  ASSERT_TRUE(path);
  EXPECT_TRUE(path->position(10).isApprox(x.tail<6>(),1e-12));
  EXPECT_TRUE(path->velocity(10).isApprox(velocity,1e-12));
  EXPECT_TRUE(path->position(10+path->duration).isApprox(goal,1e-12));
  EXPECT_LT(path->velocity(10+path->duration).norm(),1e-12);
  EXPECT_LT(path->acceleration(10+path->duration).norm(),1e-12);
  ASSERT_EQ(path->endEffectorReferences.size(), 1U);
  EXPECT_EQ(path->endEffectorReferences.frame(0), config->modelInfo.eeFrame);
  for(double t:path->endEffectorReferences.sampleTimes()) {
    x.tail<6>()=path->position(t);
    EXPECT_LE(path->velocity(t).cwiseAbs().maxCoeff(),config->armMotion.referenceVelocity+1e-6);
    EXPECT_LE(path->acceleration(t).cwiseAbs().maxCoeff(),config->armMotion.referenceAcceleration+1e-6);
    EXPECT_TRUE(path->endEffector(t).matrix().isApprox(planner->forwardKinematics(x).matrix(),1e-10));
  }
  ReferenceSnapshot snapshot;snapshot.armTrajectory=path;snapshot.currentTime=10.1;snapshot.armPaused=true;
  EXPECT_TRUE(snapshot.armReferenceAt(10.1).isApprox(snapshot.armReferenceAt(11.1),1e-12));
  EXPECT_TRUE(snapshot.endEffectorReferenceAt(10.1).matrix().isApprox(snapshot.endEffectorReferenceAt(11.1).matrix(),1e-12));
}

TEST_F(ArmReferenceTest, EquivalentAnglesRespectBoundedJointRanges) {
  vector_t goal=config->readyPosture;goal(5)=-3.86269;
  auto near=planner->nearestEquivalent(goal,config->readyPosture);
  ASSERT_EQ(near.size(),6);EXPECT_NEAR(near(5),-3.86269+2*M_PI,1e-12);
  goal(2)=M_PI+0.001;
  EXPECT_EQ(planner->nearestEquivalent(goal,config->readyPosture).size(),0);
}

TEST_F(ArmReferenceTest, GuardRejectsNonfiniteAndExpiredInputsAndDampsBoundaryMotion) {
  auto limits=interface->getExecutionInputLimits();
  vector_t state=interface->getInitialState();
  vector_t input=vector_t::Constant(8,100.0);
  auto limited=limits.limit(state,input);
  EXPECT_LE(limited.tail<6>().cwiseAbs().maxCoeff(),1.0);
  state(5)=limits.upperPosition(2)-0.001;
  EXPECT_NEAR(limits.limit(state,input)(4),0.01,1e-10);
  input(4)=-100;
  EXPECT_NEAR(limits.limit(state,input)(4),-1.0,1e-12);
  input(4)=std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(limits.limit(state,input).norm(),0.0);
  input.setConstant(0.5);
  auto raw=std::make_unique<FeedforwardController>(scalar_array_t{1,2},vector_array_t{input,input});
  JointInputLimitedController controller(std::move(raw),limits,1,2);
  EXPECT_EQ(controller.computeInput(2.01,state).norm(),0.0);
  EXPECT_GT(controller.computeInput(1.5,state).norm(),0.0);
}

TEST_F(ArmReferenceTest, PrepareCannotReleaseAnUnreadyArm) {
  auto settings=config->phaseManager;settings.stableCycles=1;settings.readyStableCycles=1;
  PhaseManager phases(settings);vector_t x=interface->getInitialState();x.head<3>().setZero();
  const Eigen::Vector3d pose=Eigen::Vector3d::Zero();
  EXPECT_EQ(phases.update(0,x,config->layout,pose,pose,true,false).phase,Phase::PREPARE);
  EXPECT_EQ(phases.update(1,x,config->layout,pose,pose,false,false).phase,Phase::PREPARE);
  EXPECT_EQ(phases.update(2,x,config->layout,pose,pose,false,true).phase,Phase::MANIPULATE);
}

TEST_F(ArmReferenceTest, FailedPlacementLatchesHoldAndDoesNotRetryEveryCycle) {
  struct Rejected : BasePlacementOptimizerInterface {
    int count=0;
    bool request(const MobileManipulatorTarget&,Completion completion,std::string&) override {
      ++count;OptimizedBasePlacement result;result.errorReason="NO_VALID_CANDIDATES";completion(result);return true;
    }
  };
  auto optimizer=std::make_shared<Rejected>();
  MobileManipulatorReferenceManager manager(config);manager.setArmReferencePlanner(planner);manager.setBasePlacementOptimizer(optimizer);
  vector_t x=interface->getInitialState(), target(7);target<<1,0,-1,0,0,0,1;
  manager.setTargetTrajectories(TargetTrajectories({0},{target},{vector_t::Zero(8)}));
  manager.preSolverRun(0,1,x);
  ASSERT_TRUE(manager.snapshot()->taskFailed);
  const auto held=manager.snapshot()->readyPosture;
  x(3)+=0.1;manager.preSolverRun(0.01,1.01,x);
  EXPECT_EQ(optimizer->count,1);
  EXPECT_TRUE(manager.snapshot()->readyPosture.isApprox(held));
}

TEST_F(ArmReferenceTest, LargeRotationJacobianAndBarrierGradientMatchFiniteDifferences) {
  const auto& info=interface->getManipulatorModelInfo();
  MobileManipulatorPinocchioMapping mapping(info);
  PinocchioEndEffectorKinematics kin(interface->getPinocchioInterface(),mapping,{info.eeFrame});
  vector_t target(7);target<<0.616385,-1.585560,0.607843,0.753383,-0.414179,0.467911,-0.204763;
  ReferenceManager reference(TargetTrajectories({0},{target}));
  EndEffectorConstraint constraint(kin,reference);
  MobileManipulatorPreComputation pre(interface->getPinocchioInterface(),info);
  vector_t x(9);x<<-0.27,-1.29,-0.20,2.703,-0.973,3.193,0.1014,1.09,-0.0612;
  const vector_t u=vector_t::Zero(8);
  pre.request(Request::Constraint+Request::Approximation,0,x,u);
  const auto jac=constraint.getLinearApproximation(0,x,pre);
  matrix_t numeric(6,9);
  for(int j=0;j<9;++j) {
    vector_t plus=x,minus=x;plus(j)+=1e-6;minus(j)-=1e-6;
    pre.request(Request::Constraint,0,plus,u);const vector_t a=constraint.getValue(0,plus,pre);
    pre.request(Request::Constraint,0,minus,u);const vector_t b=constraint.getValue(0,minus,pre);
    numeric.col(j)=(a-b)/2e-6;
  }
  EXPECT_LT((jac.dfdx-numeric).cwiseAbs().maxCoeff(),1e-6);
  const auto& costs=*interface->getOptimalControlProblem().softConstraintPtr;
  for(double speed:{3.13,3.2,15.0,300.0}) {
    vector_t v=u;v(4)=speed;const TargetTrajectories t;
    const auto approximation=costs.getQuadraticApproximation(0,x,v,t,pre);
    vector_t plus=v,minus=v;plus(4)+=1e-5;minus(4)-=1e-5;
    const double gradient=(costs.getValue(0,x,plus,t,pre)-costs.getValue(0,x,minus,t,pre))/2e-5;
    EXPECT_NEAR(approximation.dfdu(4),gradient,1e-3*std::max(1.0,std::abs(gradient)));
  }
}
}  // namespace ocs2::mobile_manipulator

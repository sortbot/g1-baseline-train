// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include <fstream>
#include "isaaclab/manager/observation_manager.h"
#include "isaaclab/manager/action_manager.h"
#include "isaaclab/assets/articulation/articulation.h"
#include "isaaclab/algorithms/algorithms.h"
#include <iostream>
#include "isaaclab/utils/utils.h"

namespace isaaclab
{

class ObservationManager;
class ActionManager;

class ManagerBasedRLEnv
{
public:
    // Constructor
    ManagerBasedRLEnv(YAML::Node cfg, std::shared_ptr<Articulation> robot_)
    :cfg(cfg), robot(std::move(robot_))
    {
        // Parse configuration
        this->step_dt = cfg["step_dt"].as<float>();
        robot->data.joint_ids_map = cfg["joint_ids_map"].as<std::vector<float>>();
        robot->data.joint_pos.resize(robot->data.joint_ids_map.size());
        robot->data.joint_vel.resize(robot->data.joint_ids_map.size());

        { // default joint positions
            auto default_joint_pos = cfg["default_joint_pos"].as<std::vector<float>>();
            robot->data.default_joint_pos = Eigen::VectorXf::Map(default_joint_pos.data(), default_joint_pos.size());
        }
        { // joint stiffness and damping
            robot->data.joint_stiffness = cfg["stiffness"].as<std::vector<float>>();
            robot->data.joint_damping = cfg["damping"].as<std::vector<float>>();
        }

        robot->update();

        // load managers
        action_manager = std::make_unique<ActionManager>(cfg["actions"], this);
        observation_manager = std::make_unique<ObservationManager>(cfg["observations"], this);
    }

    void reset()
    {
        global_phase = 0;
        episode_length = 0;
        robot->update();
        action_manager->reset();
        observation_manager->reset();
    }

    void step()
    {
        episode_length += 1;
        robot->update();

        // DEBUG: 第1步打印原始观测值
        if (episode_length == 1) {
            std::cout << "\n=== RAW OBS (step 1) ===" << std::endl;
            std::cout << "ang_vel: [" << robot->data.root_ang_vel_b[0] << ", "
                      << robot->data.root_ang_vel_b[1] << ", " << robot->data.root_ang_vel_b[2] << "]" << std::endl;
            std::cout << "gravity: [" << robot->data.projected_gravity_b[0] << ", "
                      << robot->data.projected_gravity_b[1] << ", " << robot->data.projected_gravity_b[2] << "]" << std::endl;
            std::cout << "joint_pos[0:3]: [" << robot->data.joint_pos[0] << ", "
                      << robot->data.joint_pos[1] << ", " << robot->data.joint_pos[2] << "]" << std::endl;
            std::cout << "default_pos[0:3]: [" << robot->data.default_joint_pos[0] << ", "
                      << robot->data.default_joint_pos[1] << ", " << robot->data.default_joint_pos[2] << "]" << std::endl;
            auto last_act = action_manager->action();
            std::cout << "last_action[0:3]: [" << last_act[0] << ", " << last_act[1] << ", " << last_act[2] << "]" << std::endl;
            std::cout << "========================\n" << std::endl;
        }

        auto obs = observation_manager->compute();
        auto action = alg->act(obs);
        action_manager->process_action(action);

        // DEBUG: 第一步写详细日志到文件
        if (episode_length == 1) {
            auto proc_act = action_manager->processed_actions();
            std::ofstream dbg("/tmp/velocity_debug.txt");
            dbg << "=== VELOCITY DEBUG (step 1) ===" << std::endl;
            dbg << "gravity: [" << robot->data.projected_gravity_b[0] << ", "
                << robot->data.projected_gravity_b[1] << ", " << robot->data.projected_gravity_b[2] << "]" << std::endl;
            dbg << "\nJOINT DETAILS (AI order):" << std::endl;
            for (int i = 0; i < robot->data.joint_pos.size(); ++i) {
                float diff = proc_act[i] - robot->data.joint_pos[i];
                dbg << "  J" << i << ": cur=" << robot->data.joint_pos[i]
                    << " tgt=" << proc_act[i] << " diff=" << diff;
                if (std::abs(diff) > 0.3) dbg << " [LARGE!]";
                dbg << std::endl;
            }
            dbg << "\nRAW ACTION:" << std::endl;
            for (int i = 0; i < action.size(); ++i) {
                dbg << action[i] << " ";
                if ((i + 1) % 10 == 0) dbg << std::endl;
            }
            dbg << std::endl;
            dbg.close();
            std::cout << "\n*** DEBUG WRITTEN TO /tmp/velocity_debug.txt ***\n" << std::endl;
        }
    }

    float step_dt;
    
    YAML::Node cfg;

    std::unique_ptr<ObservationManager> observation_manager;
    std::unique_ptr<ActionManager> action_manager;
    std::shared_ptr<Articulation> robot;
    std::unique_ptr<Algorithms> alg;
    long episode_length = 0;
    float global_phase = 0.0f;
};

};
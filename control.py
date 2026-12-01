#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  6 15:32:51 2023

@author: stonneau
"""

from config import LEFT_HAND, RIGHT_HAND, LEFT_HOOK, RIGHT_HOOK
import numpy as np
import pybullet as pyb
from tools import setcubeplacement, getcubeplacement

from bezier import Bezier
from path import computepath
import pinocchio as pin 

# in my solution these gains were good enough for all joints but you might want to tune this.
Kp = 300.               # proportional gain (P of PD)
Kv = 2 * np.sqrt(Kp)   # derivative gain (D of PD)
F_GRIP = 30.   # N, squeeze force of each hand on the cube
K_POS = 300.   # N/m, hook spring: pulls each hand onto its hook
K_ROT = 10.    # Nm/rad, hook spring: turns each palm flat against its face


def hookerrors(sim, robot, cube):
    '''6D error (position + angle) of each hand to its hook on the real cube,
       in the hand's own frame. Needs framesForwardKinematics for the current q.'''
    pos, quat = pyb.getBasePositionAndOrientation(sim.cubeId)     # real cube pose
    setcubeplacement(robot, cube, pin.XYZQUATToSE3(np.r_[pos, quat]))
    errs = []
    for hand, hook in ((LEFT_HAND, LEFT_HOOK), (RIGHT_HAND, RIGHT_HOOK)):
        oMhand = robot.data.oMf[robot.model.getFrameId(hand)]
        oMhook = getcubeplacement(cube, hook)
        errs.append(pin.log(oMhand.inverse() * oMhook).vector)     # same as in IK
    return errs

def controllaw(sim, robot, trajs, tcurrent, cube):
    q, vq = sim.getpybulletstate()
    q_of_t, qv_of_t , qvv_of_t = trajs 

    q_ref = q_of_t(tcurrent)
    vq_ref = qv_of_t(tcurrent)
    aq_ref = qvv_of_t(tcurrent)
    
    aq = aq_ref + Kp * (q_ref - q) + Kv * (vq_ref - vq)
    M = pin.crba(robot.model, robot.data, q)      # mass matrix
    h = pin.nle(robot.model, robot.data, q, vq)   # gravity + Coriolis
    
    tau = M @ aq + h    

    # ---- squeeze the cube ----
    pin.framesForwardKinematics(robot.model, robot.data, q)
    pin.computeJointJacobians(robot.model, robot.data, q)

    idL = robot.model.getFrameId(LEFT_HAND)
    idR = robot.model.getFrameId(RIGHT_HAND) 

    ## get the left and right hand position  
    pL = robot.data.oMf[idL].translation        
    pR = robot.data.oMf[idR].translation          

    d = (pR - pL) / np.linalg.norm(pR - pL) 
    
    JL = pin.getFrameJacobian(robot.model, robot.data, idL, pin.LOCAL_WORLD_ALIGNED)
    JR = pin.getFrameJacobian(robot.model, robot.data, idR, pin.LOCAL_WORLD_ALIGNED)

    fL = np.hstack([ F_GRIP * d, np.zeros(3)])    # left pushes toward right
    fR = np.hstack([-F_GRIP * d, np.zeros(3)])    # right pushes toward left
                                                

    tau = tau + JL.T @ fL + JR.T @ fR
    
    # feedforward: weight that Pinocchio's model doesn't know about
    #   - 1 kg PyBullet gives each empty LARM/RARM_EFF_Link
    #   - half of the cube (0.14 kg + 2 hook links at 1 kg each in PyBullet = 2.14 kg)

    f_up = np.array([0., 0., (1.0 + 2.14 / 2) * 9.81, 0., 0., 0.])
    tau = tau + JL.T @ f_up + JR.T @ f_up

    # ---- hook spring: keep each hand on its hook, flat on the cube face ----
    # error in the hand's own frame, so the Jacobian must be LOCAL (as in IK)
    nuL, nuR = hookerrors(sim, robot, cube)
    JLl = pin.getFrameJacobian(robot.model, robot.data, idL, pin.LOCAL)
    JRl = pin.getFrameJacobian(robot.model, robot.data, idR, pin.LOCAL)
    K6 = np.r_[[K_POS] * 3, [K_ROT] * 3]
    tau = tau + JLl.T @ (K6 * nuL) + JRl.T @ (K6 * nuR)

    sim.step(tau)

if __name__ == "__main__":
        
    from tools import setupwithpybullet, setupwithpybulletandmeshcat, rununtil
    from config import DT
    
    robot, sim, cube = setupwithpybullet()
    
    
    from config import CUBE_PLACEMENT, CUBE_PLACEMENT_TARGET    
    from inverse_geometry import computeqgrasppose
    from path import computepath
    
    q0,successinit = computeqgrasppose(robot, robot.q0, cube, CUBE_PLACEMENT, None)
    qe,successend = computeqgrasppose(robot, robot.q0, cube, CUBE_PLACEMENT_TARGET,  None)
    path = computepath(q0,qe,CUBE_PLACEMENT, CUBE_PLACEMENT_TARGET)

    
    #setting initial configuration
    sim.setqsim(q0)
    
    
    # trajectory: least-squares Bezier fit of the path, duration from the
    # velocity / acceleration limits (see trajectory.py)
    from trajectory import maketraj
    q_of_t, vq_of_t, vvq_of_t, total_time = maketraj(path, robot)
    trajs = (q_of_t, vq_of_t, vvq_of_t)
    print("trajectory duration: %.1f s" % total_time)
    
    tcur = 0.
    
    
    while tcur < total_time:
        rununtil(controllaw, DT, sim, robot, trajs, tcur, cube)
        tcur += DT
        if int(round(tcur / DT)) % 500 == 0:          # every 0.5 s
            p = pyb.getBasePositionAndOrientation(sim.cubeId)[0]
            print("t=%.1f  cube x=%.3f y=%.3f z=%.3f" % (tcur, *p))
        
    
    
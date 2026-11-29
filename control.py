#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  6 15:32:51 2023

@author: stonneau
"""

from config import LEFT_HAND, RIGHT_HAND
import numpy as np
import pybullet as pyb

from bezier import Bezier
from path import computepath
import pinocchio as pin 

# in my solution these gains were good enough for all joints but you might want to tune this.
Kp = 300.               # proportional gain (P of PD)
Kv = 2 * np.sqrt(Kp)   # derivative gain (D of PD)
F_GRIP = 30.   # N, squeeze force of each hand on the cube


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
    
    
    #TODO this is just an example, you are free to do as you please.
    #In any case this trajectory does not follow the path 
    #0 init and end velocities
    def maketraj(path,T): #TODO compute a real trajectory !
        pts = [path[0]] * 2 + list(path) + [path[-1]] * 2 
        q_of_t = Bezier(pts,t_max=T)
        vq_of_t = q_of_t.derivative(1)
        vvq_of_t = vq_of_t.derivative(1)
        return q_of_t, vq_of_t, vvq_of_t
    
    
    #TODO this is just a random trajectory, you need to do this yourself
    total_time=8.
    trajs = maketraj(path , total_time)   
    
    tcur = 0.
    
    
    while tcur < total_time:
        rununtil(controllaw, DT, sim, robot, trajs, tcur, cube)
        tcur += DT
        tcur += DT
        if int(round(tcur / DT)) % 500 == 0:          # every 0.5 s
            p = pyb.getBasePositionAndOrientation(sim.cubeId)[0]
            print("t=%.1f  cube x=%.3f y=%.3f z=%.3f" % (tcur, *p))
        
    
    

from conjunction_toolkit.cdm import ConjunctionEvent, ConjunctionObject
from conjunction_toolkit.dynamics import propagate_2bp_stm, propagate_2bp
from conjunction_toolkit.geometry import rtn_frame
from conjunction_toolkit.covariance import Covariance, transform_covariance
import datetime
from dataclasses import dataclass
import numpy as np

@dataclass
class Manoeuvre:
    delta_v_r: float
    delta_v_t: float
    delta_v_n: float
    
    def __post_init__(self) -> None:
        self.delta_v = np.array([self.delta_v_r, self.delta_v_t, self.delta_v_n])

    def set_frame(self, 
                  R_in2rtn: np.ndarray) -> None:
        self.R_in2rtn = R_in2rtn
        self.delta_v_in = self.R_in2rtn.T @ self.delta_v


def new_conjunction_after_manoeuvre(event: ConjunctionEvent, 
                                    manoeuvre: Manoeuvre, 
                                    days_before_TCA: float, 
                                    days_after_man: float):

    MU_EARTH = 3.986004418e14
    DAYS_TO_SECONDS = 3600*24

    # Get states at predicted TCA
    r_target_old_TCA = event.object1.position
    v_target_old_TCA = event.object1.velocity
    x_target_old_TCA = np.concatenate((r_target_old_TCA, v_target_old_TCA))
    r_chaser_old_TCA = event.object2.position
    v_chaser_old_TCA = event.object2.velocity
    x_chaser_old_TCA = np.concatenate((r_chaser_old_TCA, v_chaser_old_TCA))
    in2rtn_target_old_TCA = rtn_frame(r_target_old_TCA, v_target_old_TCA)
    in2rtn_chaser_old_TCA = rtn_frame(r_chaser_old_TCA, v_chaser_old_TCA)
    rtn2in_target_old_TCA = in2rtn_target_old_TCA.T
    rtn2in_chaser_old_TCA = in2rtn_chaser_old_TCA.T

    # Get predicted covariance (Transformed to inertial)
    P_target_old_TCA = transform_covariance(event.object1.covariance, rtn2in_target_old_TCA)
    P_chaser_old_TCA = transform_covariance(event.object2.covariance, rtn2in_chaser_old_TCA)
    
    # Go to maneuver time
    maneuver_time = event.tca - datetime.timedelta(days=days_before_TCA)
    _, x_target_prop1, Phi_target_old_TCA_to_man, _ = propagate_2bp_stm([0, -days_before_TCA*DAYS_TO_SECONDS], x_target_old_TCA, MU_EARTH)
    _, x_chaser_prop1, Phi_chaser_old_TCA_to_man, _ = propagate_2bp_stm([0, -days_before_TCA*DAYS_TO_SECONDS], x_chaser_old_TCA, MU_EARTH)
    x_target_man_minus = x_target_prop1[:, -1]
    x_chaser_man_minus = x_chaser_prop1[:, -1]
    P_target_man = P_target_old_TCA.propagate(Phi_target_old_TCA_to_man)
    P_chaser_man = P_chaser_old_TCA.propagate(Phi_chaser_old_TCA_to_man)

    # Apply Manoeuvre
    R_in2rtn_target_man = rtn_frame(x_target_man_minus[:3], x_target_man_minus[3:])
    manoeuvre.set_frame(R_in2rtn_target_man)
    delta_x_man = np.concatenate((np.array([0, 0, 0]), manoeuvre.delta_v_in))
    x_target_man_plus = x_target_man_minus + delta_x_man
    x_chaser_man_plus = x_chaser_man_minus 

    # Propagate States after Manoeuvre
    time = np.linspace(0, days_after_man*DAYS_TO_SECONDS, 10_000)
    _, x_target, _, Phi_target = propagate_2bp_stm(time, x_target_man_plus, MU_EARTH)
    _, x_chaser, _, Phi_chaser = propagate_2bp_stm(time, x_chaser_man_plus, MU_EARTH)

    # Find relative distance minimum
    x_relative = x_target - x_chaser
    distance = np.linalg.norm(x_relative[:3, :], 2, 0)
    index_min_dist = np.argmin(distance)
    
    # Go to new TCA
    time_new_TCA = time[index_min_dist]
    new_TCA_datetime = maneuver_time + datetime.timedelta(seconds=time_new_TCA)
    Phi_target_man_to_new_TCA = Phi_target[:, index_min_dist].reshape(6, 6)
    Phi_chaser_man_to_new_TCA = Phi_chaser[:, index_min_dist].reshape(6, 6)
    x_target_new_TCA = x_target[:, index_min_dist]
    x_chaser_new_TCA = x_chaser[:, index_min_dist]
    in2rtn_target_new_TCA = rtn_frame(x_target_new_TCA[:3], x_target_new_TCA[3:])
    in2rtn_chaser_new_TCA = rtn_frame(x_chaser_new_TCA[:3], x_chaser_new_TCA[3:])

    # Covariance Propagation (done in inertial, then transformed to rtn)
    P_target_new_TCA_inertial = P_target_man.propagate(Phi_target_man_to_new_TCA)
    P_chaser_new_TCA_inertial = P_chaser_man.propagate(Phi_chaser_man_to_new_TCA)
    P_target_new_TCA = transform_covariance(P_target_new_TCA_inertial, in2rtn_target_new_TCA)
    P_chaser_new_TCA = transform_covariance(P_chaser_new_TCA_inertial, in2rtn_chaser_new_TCA)

    # Object 1
    new_object1 = ConjunctionObject(
        name='TARGET',
        reference_frame='GCRS',
        position =x_target_new_TCA[:3], 
        velocity=x_target_new_TCA[3:], 
        covariance=P_target_new_TCA, 
        area_pc=event.object1.area_pc, 
        tca=new_TCA_datetime)

    # Object 2
    new_object2 = ConjunctionObject(
            name='CHASER',
            reference_frame='GCRS',
            position =x_chaser_new_TCA[:3], 
            velocity=x_chaser_new_TCA[3:], 
            covariance=P_chaser_new_TCA, 
            area_pc=event.object2.area_pc, 
            tca=new_TCA_datetime)

    # New Event 
    new_event = ConjunctionEvent(
        tca=new_TCA_datetime, 
        object1=new_object1, 
        object2=new_object2, 
        miss_distance_reported=None, 
        relative_speed_reported=None, 
        poc_reported=None, 
        poc_method_reported=None, 
        hbr=event.hbr, 
        poc=None
    )

    return new_event

def old_event_after_maneuvre(event: ConjunctionEvent, 
                             manoeuvre: Manoeuvre, 
                             days_before_TCA: float):

    MU_EARTH = 3.986004418e14
    DAYS_TO_SECONDS = 3600*24

    # Get states at predicted TCA
    r_target_old_TCA = event.object1.position
    v_target_old_TCA = event.object1.velocity
    x_target_old_TCA = np.concatenate((r_target_old_TCA, v_target_old_TCA))
    r_chaser_old_TCA = event.object2.position
    v_chaser_old_TCA = event.object2.velocity
    x_chaser_old_TCA = np.concatenate((r_chaser_old_TCA, v_chaser_old_TCA))
    in2rtn_target_old_TCA = rtn_frame(r_target_old_TCA, v_target_old_TCA)
    in2rtn_chaser_old_TCA = rtn_frame(r_chaser_old_TCA, v_chaser_old_TCA)
    rtn2in_target_old_TCA = in2rtn_target_old_TCA.T
    rtn2in_chaser_old_TCA = in2rtn_chaser_old_TCA.T

    # Get predicted covariance (Transformed to inertial)
    P_target_old_TCA = transform_covariance(event.object1.covariance, rtn2in_target_old_TCA)
    P_chaser_old_TCA = transform_covariance(event.object2.covariance, rtn2in_chaser_old_TCA)
    
    # Go to maneuver time
    maneuver_time = event.tca - datetime.timedelta(days=days_before_TCA)
    _, x_target_prop1, Phi_target_old_TCA_to_man, _ = propagate_2bp_stm([0, -days_before_TCA*DAYS_TO_SECONDS], x_target_old_TCA, MU_EARTH)
    _, x_chaser_prop1, Phi_chaser_old_TCA_to_man, _ = propagate_2bp_stm([0, -days_before_TCA*DAYS_TO_SECONDS], x_chaser_old_TCA, MU_EARTH)
    x_target_man_minus = x_target_prop1[:, -1]
    x_chaser_man_minus = x_chaser_prop1[:, -1]
    P_target_man = P_target_old_TCA.propagate(Phi_target_old_TCA_to_man)
    P_chaser_man = P_chaser_old_TCA.propagate(Phi_chaser_old_TCA_to_man)

    # Apply Manoeuvre
    R_in2rtn_target_man = rtn_frame(x_target_man_minus[:3], x_target_man_minus[3:])
    manoeuvre.set_frame(R_in2rtn_target_man)
    delta_x_man = np.concatenate((np.array([0, 0, 0]), manoeuvre.delta_v_in))
    x_target_man_plus = x_target_man_minus + delta_x_man
    x_chaser_man_plus = x_chaser_man_minus 

    # Propagate forward to old TCA 
    time = np.linspace(0, days_before_TCA*DAYS_TO_SECONDS, 10_000)
    _, x_target, _, Phi_target = propagate_2bp_stm(time, x_target_man_plus, MU_EARTH)
    _, x_chaser, _, Phi_chaser = propagate_2bp_stm(time, x_chaser_man_plus, MU_EARTH)

    Phi_target_man_to_new_TCA = Phi_target[:, -1].reshape(6, 6)
    Phi_chaser_man_to_new_TCA = Phi_chaser[:, -1].reshape(6, 6)
    x_target_new_TCA = x_target[:, -1]
    x_chaser_new_TCA = x_chaser[:, -1]
    in2rtn_target_new_TCA = rtn_frame(x_target_new_TCA[:3], x_target_new_TCA[3:])
    in2rtn_chaser_new_TCA = rtn_frame(x_chaser_new_TCA[:3], x_chaser_new_TCA[3:])

    # Covariance Propagation (done in inertial, then transformed to rtn)
    P_target_new_TCA_inertial = P_target_man.propagate(Phi_target_man_to_new_TCA)
    P_chaser_new_TCA_inertial = P_chaser_man.propagate(Phi_chaser_man_to_new_TCA)
    P_target_new_TCA = transform_covariance(P_target_new_TCA_inertial, in2rtn_target_new_TCA)
    P_chaser_new_TCA = transform_covariance(P_chaser_new_TCA_inertial, in2rtn_chaser_new_TCA)

    # Object 1
    new_object1 = ConjunctionObject(
        name='TARGET',
        reference_frame='GCRS',
        position =x_target_new_TCA[:3], 
        velocity=x_target_new_TCA[3:], 
        covariance=P_target_new_TCA, 
        area_pc=event.object1.area_pc, 
        tca=event.tca)

    # Object 2
    new_object2 = ConjunctionObject(
            name='CHASER',
            reference_frame='GCRS',
            position =x_chaser_new_TCA[:3], 
            velocity=x_chaser_new_TCA[3:], 
            covariance=P_chaser_new_TCA, 
            area_pc=event.object2.area_pc, 
            tca=event.tca)

    # New Event 
    modified_event = ConjunctionEvent(
        tca=event.tca, 
        object1=new_object1, 
        object2=new_object2, 
        miss_distance_reported=None, 
        relative_speed_reported=None, 
        poc_reported=None, 
        poc_method_reported=None, 
        hbr=event.hbr, 
        poc=None
    )

    return modified_event






    





    

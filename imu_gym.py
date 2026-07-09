import gym
from gym import spaces
import numpy as np


class IMUCorrectionEnv(gym.Env):

    def __init__(self, imu_true, imu_drift):

        super().__init__()

        """
        imu_true:
            Nx6
            [ax ay az gx gy gz]

        imu_drift:
            Nx6
        """

        self.imu_true = imu_true
        self.imu_drift = imu_drift

        self.index = 0
        self.length = len(imu_true)


        # Observation:
        # drifted IMU + true IMU
        #
        # [ax ay az gx gy gz,
        #  ax_d ay_d az_d gx_d gy_d gz_d]

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(12,),
            dtype=np.float32
        )


        # Action:
        #
        # delta bias:
        # 3 accel + 3 gyro
        #
        # delta scale:
        # 3 accel + 3 gyro
        #
        # delta misalignment:
        # 6 accel + 6 gyro

        action_dim = 24

        self.action_space = spaces.Box(
            low=-1e-3,
            high=1e-3,
            shape=(action_dim,),
            dtype=np.float32
        )


        # initial error model

        self.Ma = np.eye(3)
        self.Mg = np.eye(3)

        self.Sa = np.eye(3)
        self.Sg = np.eye(3)

        self.ba = np.zeros(3)
        self.bg = np.zeros(3)



    def reset(self):

        self.index = 0

        obs = self._get_obs()

        return obs.astype(np.float32)



    def step(self, action):

        self._update_error_model(action)


        imu_drift = self.imu_drift[self.index]


        corrected = self.correct_imu(
            imu_drift
        )


        target = self.imu_true[self.index]


        error = corrected-target


        reward = -np.mean(error**2)


        self.index += 1


        done = (
            self.index >= self.length-1
        )


        obs = self._get_obs()


        return (
            obs.astype(np.float32),
            reward,
            done,
            {}
        )



    def _get_obs(self):

        true = self.imu_true[self.index]

        drift = self.imu_drift[self.index]

        return np.concatenate(
            [
                true,
                drift
            ]
        )



    def _update_error_model(self, action):

        """
        action:

        [dba(3),
         dbg(3),
         dSa(3),
         dSg(3),
         dMa(6),
         dMg(6)]

        """


        self.ba += action[0:3]

        self.bg += action[3:6]


        self.Sa += np.diag(
            action[6:9]
        )


        self.Sg += np.diag(
            action[9:12]
        )


        self.Ma += self._make_M(
            action[12:18]
        )


        self.Mg += self._make_M(
            action[18:24]
        )



    def _make_M(self,x):

        return np.array(
            [
                [0,x[0],x[1]],
                [x[2],0,x[3]],
                [x[4],x[5],0]
            ]
        )



    def correct_imu(self, imu):

        acc = imu[:3]
        gyro = imu[3:]


        acc_corr = (
            np.linalg.inv(self.Ma)
            @
            np.linalg.inv(self.Sa)
            @
            acc
            -
            self.ba
        )


        gyro_corr = (
            np.linalg.inv(self.Mg)
            @
            np.linalg.inv(self.Sg)
            @
            gyro
            -
            self.bg
        )


        return np.concatenate(
            [
                acc_corr,
                gyro_corr
            ]
        )
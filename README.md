 self wheel steering  with reinforcement learning:

 This workshop goes from the reinforcement learning basics , Q function and Belmann equation,
Through DQN algorithm for discrete state space all the way to  the Actor-Critic within the policy-feedback  RL architecture.
is one instance of the Actor-Critic algorithms.
The project is associated with classic control closed loop problems  simulating a vehicle in a curvy road try to keep its lane in the road.
Instead of classic control techniques is utilize the Deep Deterministic Policy Gradient (DDPG) algorithm for control-like problem solving.
This project is  composed of  5 Neural networks each one  has its own purpose ( as detailed in the pdf).
Every movement is recorded and logged into a replay buffer  that is used for the learning process.
Similar to most of the DL problems it has its own hyperparameter environment ( replaybuffer size , NN characteristics etc)
You may install the python venv running the batch file and try to modify and play with the hyperparameters.

simulator start from 36 Knots 

![keepLane0](https://github.com/user-attachments/assets/bde8e4eb-d0af-42c6-b5d3-a6f4d3a7374b)

 within neural networks learning procedure  - simulator accelerate to 100 Knots 
 environment state space can be found in the upper left rect.
 
 ![keepLane](https://github.com/user-attachments/assets/44f5b3f2-cea0-440e-b7a4-45d8a9166587)

 
Enjoy !

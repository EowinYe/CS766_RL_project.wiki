_Dongqiangzi Ye, Haozhen Wu, Jennifer Cao_

**Motivation**:

Traditional machine learning methods, especially supervised learning algorithms, have achieved significant results over the past decade in tasks like image classification and voice recognition. These algorithms typically have fixed input and output label associated with them. However, in order the achieve artificial general intelligence, we need to be able to automatically information from a more complicated environment like our real world, where there may not have a direct result associated with each movement and the input features may not be directly available. To simulate this real world situation, video game serves as a natural choice. We would like to use reinforcement learning to directly learning movements based on image of game and finally learn to play video games.

***Demo:***

Observation: a frame of this video game, (210, 160, 3) 3-d matrix containing all rgb pixels. 

Reward: binary value(0/1), 1 for hitting the brick, and 0 otherwise.

Action: left/right/up/down/don’t move

Step: mapping action space above

State: a set of frames

![](https://github.com/EowinYe/CS766_RL_project/blob/master/video/stable_baselines/video4.gif?raw=true)

**Introduction**:

As Reinforcement Learning combined with deep neural networks making amazing achievements recently, we explore such applications in Computer Vision. Open AI Gym contains a bunch of Reinforcement Learning environments with a common interface, including some interesting Computer Vision scenarios, provides a simple way to explore these applications. 

Reinforcement Learning is a kind of goal-oriented algorithms, which can reward a prediction step by step instead of immediately giving the outcomes at once. That is, Reinforcement learning is dynamic and the prediction will be based on agent state and environment state. For example, consider maximizing the points won in a game over multiple moves. In Reinforcement Learning Model, they can start from a blank slate, and then achieve superhuman performance. 

Reinforcement learning in computer vision is a task that treats images as inputs and optimizes final game scores. Instead of using Q-table to find actions for each time step, we apply deep neural networks, where parameters are far less than Q-table, to map states (images) to values (value function) or map states to policy (policy function). In our project, we will analyze different methods in OpenAi Gym Atari, such as DQN, double DQN, policy gradient, actor-critic and so all. 


**Background**:


Data (OpenAI GYM):
Open AI Gym is a toolkit for Reinforcement Learning research, which contains a collection of RL environments with a common interface. Besides, it also provides researchers with a community through a website(gym.openai.com), where people can share results and compare different algorithms.

Reinforcement learning algorithms are trying to maximize the total reward as an agent interacts with the environment. To achieve this goal, Gym breaks an agent’s experience into different episodes, randomly initializes agent’s state from a distribution and maximize the expectation of total reward per episode, thus achieving a higher level of performance in as few episodes as possible.

There are multiple environments available in Gym, ranging from easy to hard and contains a lot of classic benchmarks. For example, the Atari Environment contains classic Atari games, 2D and 3D robots can control a robot in simulation, classic control and toy context includes a bunch of small-scale tasks from RL literature. By sharing a common interface Gym allows people to develop general RL algorithms. Among these environments, we can see there exists a lot of interesting applications of reinforcement learning in computer vision.


**Methods:**

***Input Data:***


We take screenshot of video games and stack 4 continuous screenshot together so that the algorithm is able to learn additional information such as direction, velocity, acceleration and etc.

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/breakout.png?raw=true)

***Algorithms:***

Reinforcement Learning is a task which an agent interacts with an environment with a sequence of actions, observations and rewards. More specifically, an agent learns to optimize a policy ![](http://latex.codecogs.com/gif.latex?\\pi) thats maps a sequence of observation ![](http://latex.codecogs.com/gif.latex?h_t=(s_0,a_0,x_1,...,a_{t-1},x_t)) to next action ![](http://latex.codecogs.com/gif.latex?a_t). These sequences is Markov decision process (MDP) that each sequence is a distinct state. Existing reinforcement learning methods can be categorized into value-based techniques, policy-based techniques and actor-critics. In this project, we will try these three approaches correspondingly.

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/flow.png?raw=true)

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/flow2.png?raw=true)

**Value-Based Methods:**

Q-Learning[2] and Deep Q-Learning[1] are basic concepts for reinforcement learning. They update Q-value (Q-table) for each action based on different states. Q-value is defined as this:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/1.png)

Where ![](http://latex.codecogs.com/gif.latex?Q^*(s,a)) is an action-value function whose input is a image (state) and output are rewards for each action.

We use following equation to update ![](http://latex.codecogs.com/gif.latex?Q^*(s,a)):

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.png)

The first term ![](http://latex.codecogs.com/gif.latex?r+\\gamma\\max\\limits_{a^{'}}{Q(s^{'},a^{'};\\theta)})is next Q-value and the second term ![](http://latex.codecogs.com/gif.latex?Q(s,a;\\theta)) is present Q-value. So this error means Q-value is expected to be convergent.

[1] used a data-set D to store the agent's experiences, then sample minibatch transitions (like SGD) from D to update ![](http://latex.codecogs.com/gif.latex?\\theta).

As we can see from (2), the first term and the second term use the same parameters to calculate the error. We call the first term as Q-target and second term as Q-current. If we use the same parameters ![](http://latex.codecogs.com/gif.latex?\\theta) to estimate these two terms, there is a big correlation between errors and the parameters. To solve this problem we fix the parameters for Q-target as $\theta^-$, then the first term becomes:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/3.png)

Where we will update the ![](http://latex.codecogs.com/gif.latex?\\theta^-) after some time steps.

Double DQN [3] handles the problem of the overestimation of Q-values. This problems is caused by (3). Since we use ![](http://latex.codecogs.com/gif.latex?\\theta^-) to chose action, this can lead to false positive. So we modify (3):

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/4.png)

Where we use current Q-values to choose actions.

**Policy-Based Methods**

There are several flaws in value-based methods. At first, they can have a big oscillation while training since small changes of the parameter will change choices of actions dramatically. Second they have poor performance if the action space is high dimensional or even continuous. Third they can not handle stochastic policies. Instead of learning value function, policy-based methods [4,5] learn policy function directly which maps states to actions. Policy function is defined as this:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.1.png)

And we want to use a score function to measure the policy function:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.2.png)

There are three methods to calculates the score function.

First if we always start at some state s, we could use this:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.3.png)

Second if we calculate the score function in a continuous environment, we could use this:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.4.png)

Where ![](http://latex.codecogs.com/gif.latex?d(s)) is the distribution of each state.

Third we can use the average reward per time step:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.5.png)

Then we can update the parameters by this:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.2.6.png)

By Stochastic Gradient Ascent, we can remove the expectation term:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/5.png)

**Actor-Critics**

The policy-based methods [6] have a problem that they would update the parameters after the whole episode and the value-based methods also have some other problems. Actor-critics is a hybrid method to solve these problem. Its idea is use two neural networks to represent value function and policy function. Then it will update one parameters with other neural network. We can modify the (2) and (5).

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/6.png)

Where the action ![](http://latex.codecogs.com/gif.latex?a_{t+1}) is generated by policy function and the reward ![](http://latex.codecogs.com/gif.latex?Q(s_t,a_t;\\theta_v)) is generated by value function.

We can define this Advantage function to replace the value function:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.3.1.jpg)

However hyperparameters for reinforcement learning is hard to decided and the training process is much unstable. The state-of-art algorithm PPO solve this problem by considering another loss function:

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/2.3.2.jpg)

**Experiments/Setting**

GPU: RTX2070

Environment: OpenAI Gym Atari

Deep Learning Framework: Tensorflow 1.8

Algorithm:

* Value-Based: DQN, DDQN
* Policy-Based: CNN + Softmax loss
* Actor-Critic: PPO (Single-threaded), PPO(Multithreading by OpenAI Stable Baselines)

**Results:**

Q-Learning suffer from substantial overestimations, which are usually not uniform.    
Double Q-Learning can reduce the effect of overestimations, s.t. it can learn faster and achieves higher scores

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/qvalue.png?raw=true)

Double Q-Learning has a similar performance as  Q-Learning. Policy Gradient fails to converge

![](https://github.com/EowinYe/CS766_RL_project/blob/master/pic/result2.png?raw=true)

Valued-based (DQN) (10 hours)

![](https://github.com/EowinYe/CS766_RL_project/blob/master/video/DQN_Breakout-v0/video3.gif?raw=true)

Value-based (DDQN) (10 hours)

![](https://github.com/EowinYe/CS766_RL_project/blob/master/video/DDQN_Breakout-v0/video2.gif?raw=true)

As we can see from above plots, Double Q-Learning achieves a slightly higher score than Q-Learning in “Breakout”.

Actor-Critic (PPO) (5 hours)

![](https://github.com/EowinYe/CS766_RL_project/blob/master/video/stable_baselines/video4.gif?raw=true)

![](https://github.com/EowinYe/CS766_RL_project/blob/master/video/stable_baselines/video5.gif?raw=true)

Actor-Critic surpasses previous methods, achieves a higher score in shorter learning session.

**Discussion:**

What we learn?    
The concepts of reinforcement learning    
The classical methods to solve reinforcement learning problems    
The popular tools (OpenAI gym, Tensorflow, StableBaselines)    

Future work
Try more complicated environments    
Try multi-agent algorithm in complex environments (like StarCraft)    

-----------------------
The project proposal can be found here:     
https://docs.google.com/document/d/18X_-fLBhoBd6K3pc8nhol-TBpo2BQ4cDDLyqfLSbRv8/edit?usp=sharing

The project mid-term report can be found here:
https://github.com/EowinYe/CS766_RL_project/blob/master/CS766_Midterm_Report.pdf

The presentation slides can be found here:
https://docs.google.com/presentation/d/1UhDHl8loiOFGfPXGnoDkgCYG1QM8kK0uHrKC5p7FP0U/edit?usp=sharing

The project code can be found here:
https://github.com/EowinYe/CS766_RL_project

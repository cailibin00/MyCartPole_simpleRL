# README
- 这是我强化学习的第一个项目

## DQN
Q-learning是直接查表，而我们通过一个神经网络来维护这个表格
1. 输入：state : [位置 ， 速度 ， 杆角度 ， 杆角速度]
2. 输出：[向左的Q ， 向右的Q]

## 损失函数
![alt text](./images/image.png)

$$L = (Q_{target} - Q_{pred}(s,a))^2 $$


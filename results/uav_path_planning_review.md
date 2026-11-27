# 无人机路径规划：文献综述



## 一、引言

无人机路径规划涉及算法设计、数据质量、任务评价与真实部署之间的联动。本综述以经过相关性筛选的30篇代表性论文为基础，按研究问题而不是按论文逐篇排列，重点比较方法演进、互补证据和仍待解决的约束。检索阶段保留不少于40篇候选文献，随后按连续相关性评分筛选30篇高相关论文，并将研究问题、方法、发现和局限性共同用于主题组织。



## 2、学习驱动的在线导航与避障

强化学习、物理信息网络与策略学习用于动态环境中的在线路径决策。

这一方向从离线地图上的策略学习逐步转向动态场景决策。[ref_001]、[ref_002]、[ref_003]分别代表数据采集—避碰联合建模、点到点强化学习和物理先验约束；[ref_004]、[ref_005]、[ref_006]进一步处理双DQN避障、特权信息训练以及全局—局部地图融合。共同趋势是把感知、预测和规划合并到策略中，但方法差异在于安全保证来自奖励塑形、物理约束还是显式局部规划器。

学习方法在环境变化时更灵活，却容易受训练分布、奖励设计和传感噪声影响。后续评价应同时报告碰撞率、成功率、路径效率、推理时延和分布外场景表现，并与可解释的优化或搜索方法进行同条件对比。



## 3、能耗、覆盖与数据采集优化

研究航速、覆盖质量、通信约束和能量预算之间的多目标权衡。

覆盖任务的核心不是单纯缩短路径，而是联合管理航速、通信、观测质量和电池预算。[ref_007]、[ref_008]、[ref_009]展示了最优航速、低能耗避障与复杂排除区覆盖的不同建模方式；[ref_010]、[ref_011]、[ref_012]则把注意力强化学习、网络通信能耗和观测质量约束纳入规划。由此可见，同一路径在飞行能耗、数据新鲜度或链路质量目标下可能产生完全不同的最优解。

现有结果多在特定地图、电池模型或通信假设下比较，跨论文指标并不完全可比。高质量验证应固定任务区域与载荷，公开能耗模型，并加入风场、电池老化和链路中断的敏感性分析。



## 4、多无人机协同、故障与安全约束

通过任务分配、编队、碰撞约束和鲁棒规划保证多机系统可执行性。

多机规划把单机避障扩展为任务分配、时空解耦和故障恢复的联合问题。[ref_013]、[ref_014]、[ref_015]分别关注表演机群故障疏散、UGV—UAV协作与受干扰环境中的任务韧性；[ref_016]、[ref_017]、[ref_018]通过序列凸优化、群智能和有限时域编队处理城市筛查、群体轨迹与方向感知碰撞约束。方法之间呈互补关系：集中优化便于施加硬约束，分布式或启发式方法更适合规模扩展。

主要薄弱点是通信假设通常过于理想，大规模机群中求解时延与冲突传播也缺少统一测量。未来应报告失联、定位漂移、单机失效和异构动力学条件下的最坏情况性能。



## 5、配送、取样与车机协同物流

结合列生成、车辆路径、启发式和学习方法解决真实配送与取样流程。

真实物流场景要求航迹规划与订单分配、车辆路线和服务时间窗同时求解。[ref_019]、[ref_020]、[ref_021]用列生成、动态车辆路由和物理感知车机协同刻画取样或配送任务；[ref_022]、[ref_023]、[ref_024]进一步比较安全导向物流、混合量子优化以及人类骑手—无人机协同。证据表明，若先固定订单再规划路径，往往会错失系统级成本最优。

这类研究容易因法规、载荷、充电和起降点假设不同而得到不可直接迁移的结论。除距离和成本外，还应评价准时率、故障恢复、噪声影响与运营公平性。



## 6、经典运动规划与动态约束

以势场、采样、速度障碍和进化算法处理可解释的运动学与安全约束。

经典运动规划仍是安全可解释性的重要基线。[ref_025]、[ref_026]、[ref_027]提供自主规划综述、实时避障算法和应急救援鲁棒规划；[ref_028]、[ref_029]、[ref_030]比较势场、RRT—速度障碍和差分进化在三维、交通管理与运动学约束中的作用。相比端到端学习，这些方法能明确表达碰撞边界与动力学约束，但在高维动态环境中更依赖预测质量和搜索效率。

后续工作宜将经典规划器作为学习系统的安全层或回退策略，并在同一仿真与实飞协议下比较可行率、最坏求解时间和路径平滑性，而非只比较平均路径长度。



## 总结与展望

现有研究已经形成从基础架构、任务专用方法到更具迁移能力系统的清晰路径。未来工作应优先加强跨数据集与跨场景验证，报告失败案例和资源消耗，并把安全、可解释性与复现性纳入同一评价框架。对于覆盖仍偏弱的子主题，系统会基于反思结果生成新的英文检索式，定向补充论文、去重后重新完成筛选、主题组织、关系分析和综述生成，从而形成可审计的闭环。

## 参考文献

[ref_001] Xueyuan Wang, M. Cenk Gursoy, Tugba Erpek, Yalin E. Sagduyu. Learning-Based UAV Path Planning for Data Collection with Integrated Collision Avoidance. eess.SP, 2023. https://arxiv.org/abs/2312.06225v1

[ref_002] Salim Oyinlola, Nitesh Subedi, Soumik Sarkar. Reinforcement Learning for Autonomous Point-to-Point UAV Navigation. cs.RO, 2025. https://arxiv.org/abs/2509.13943v1

[ref_003] Shuning Zhang. A Physics-Informed Neural Network Approach for UAV Path Planning in Dynamic Environments. cs.RO, 2025. https://arxiv.org/abs/2510.21874v1

[ref_004] Nishant Doshi, Amey Sutavani, Sanket Gujar. Learning Obstacle Avoidance using Double DQN for Quadcopter Navigation. cs.RO, 2025. https://arxiv.org/abs/2509.18734v2

[ref_005] Junqiao Wang, Zhongliang Yu, Dong Zhou, Jiaqi Shi, Runran Deng. Vision-Based Deep Reinforcement Learning of UAV Autonomous Navigation Using Privileged Information. cs.RO, 2024. https://arxiv.org/abs/2412.06313v1

[ref_006] Mirco Theile, Harald Bayerlein, Richard Nai, David Gesbert, Marco Caccamo. UAV Path Planning using Global and Local Map Information with Deep Reinforcement Learning. cs.RO, 2020. https://arxiv.org/abs/2010.06917v4

[ref_007] Denys Datsko, Frantisek Nekovar, Robert Penicka, Martin Saska. Energy-aware Multi-UAV Coverage Mission Planning with Optimal Speed of Flight. cs.RO, 2024. https://arxiv.org/abs/2402.10529v1

[ref_008] Jordan Leyva, Nahim J. Moran Vera, Yihan Xu, Adrien Durasno, Christopher U. Romero, Tendai Chimuka, Gabriel O. Huezo Ramirez, Ziqian Dong, Roberto Rojas-Cessa. EcoFlight: Finding Low-Energy Paths Through Obstacles for Autonomous Sensing Drones. cs.RO, 2025. https://arxiv.org/abs/2511.12618v1

[ref_009] Shadman Tajwar Shahid, Shah Md. Ahasan Siddique, Md. Mahidul Alam. UAV survey coverage path planning of complex regions containing exclusion zones. cs.RO, 2024. https://arxiv.org/abs/2411.07053v2

[ref_010] Praveen Kumar, Priyadarshni, Rajiv Misra. ARDDQN: Attention Recurrent Double Deep Q-Network for UAV Coverage Path Planning and Data Harvesting. cs.LG, 2024. https://arxiv.org/abs/2405.11013v1

[ref_011] Mohamed Samshad, Ketan Rajawat. Communication and Energy-Aware Multi-UAV Coverage Path Planning for Networked Operations. cs.RO, 2024. https://arxiv.org/abs/2411.02772v3

[ref_012] Jiawei Wang, Weiwei Wu, Yijing Wang, Yan Lyu, Vincent Chau. UAV Path Planning for Object Observation with Quality Constraints: A Dynamic Programming Approach. cs.RO, 2023. https://arxiv.org/abs/2312.04943v2

[ref_013] Minhyuk Park, Aloysius K. Mok, Tsz-Chiu Au. Robust Evacuation for Multi-Drone Failure in Drone Light Shows. cs.RO, 2026. https://arxiv.org/abs/2601.06728v1

[ref_014] Ninh Nguyen, Srinivas Akella. Dynamic UGV-UAV Cooperative Path Planning in Uncertain Environments. cs.RO, 2026. https://arxiv.org/abs/2604.25267v1

[ref_015] Michael J. Gaiewski, Sergey N. Vecherin, Laurel P. Williams, Igor Linkov. Planning for Mission Efficiency, Robustness, and Resilience for Unmanned Autonomous Systems (UASs) in Contested Environments. physics.soc-ph, 2026. https://arxiv.org/abs/2607.17085v1

[ref_016] Kaiyuan Chen, Zhengjie Hu, Shaolin Zhang, Yuanqing Xia, Wannian Liang, Shuo Wang. Enhanced Trust Region Sequential Convex Optimization for Multi-Drone Thermal Screening Trajectory Planning in Urban Environments. cs.RO, 2025. https://arxiv.org/abs/2506.06012v3

[ref_017] Minze Li, Wei Zhao, Ran Chen, Mingqiang Wei. Improved particle swarm optimization algorithm: multi-target trajectory optimization for swarm drones. cs.RO, 2025. https://arxiv.org/abs/2507.13647v2

[ref_018] Hossein B. Jond, Logan Beaver, Martin Jiroušek, Naiemeh Ahmadlou, Veli Bakırcıoğlu, Martin Saska. Flatness-based Finite-Horizon Multi-UAV Formation Trajectory Planning and Directionally Aware Collision Avoidance Tracking. cs.RO, 2025. https://arxiv.org/abs/2506.23129v2

[ref_019] Amirhossein Abbaszadeh, Hossein Hashemi Doulabi. Drone-Aided Blood Collection Routing Problem: A Column Generation Approach. math.OC, 2026. https://arxiv.org/abs/2601.20693v1

[ref_020] Manish Kolachalam, Rani Malhotra. Reward-Density Heuristic for Dynamic Multi-Vehicle Routing: Performance and Computational Efficiency. cs.AI, 2026. https://arxiv.org/abs/2607.06066v1

[ref_021] Yineng Sun, Armin Fügenschuh, Vikrant Vaze. Physics-aware Truck and Drone Delivery Planning Using Optimization & Machine Learning. math.OC, 2025. https://arxiv.org/abs/2507.16259v1

[ref_022] Maharshi Shastri, Ujjval Shrivastav. Optimizing Delivery Logistics: Enhancing Speed and Safety with Drone Technology. cs.RO, 2025. https://arxiv.org/abs/2507.17253v1

[ref_023] James B. Holliday, Darren Blount, Hoang Quan Nguyen, Samee U. Khan, Khoa Luu. QUADRO: A Hybrid Quantum Optimization Framework for Drone Delivery. cs.ET, 2025. https://arxiv.org/abs/2503.24301v1

[ref_024] Yang Liu, Yitong Shang, Sen Li. Joint Infrastructure Planning and Order Assignment for On-Demand Food-Delivery Services with Coordinated Drones and Human Couriers. eess.SY, 2025. https://arxiv.org/abs/2501.14325v1

[ref_025] Kelen C. Teixeira Vivaldini, Robert Pěnička, Martin Saska. Decision-Making-Based Path Planning for Autonomous UAVs: A Survey. cs.RO, 2025. https://arxiv.org/abs/2508.09304v1

[ref_026] Jingwen Wei. Real-Time Obstacle Avoidance Algorithms for Unmanned Aerial and Ground Vehicles. cs.RO, 2025. https://arxiv.org/abs/2506.20311v1

[ref_027] Junteng Mao, Ziye Jia, Hanzhi Gu, Chenyu Shi, Haomin Shi, Lijun He, Qihui Wu. Robust UAV Path Planning with Obstacle Avoidance for Emergency Rescue. cs.RO, 2025. https://arxiv.org/abs/2501.09338v1

[ref_028] Ana Batinovic, Jurica Goricanec, Lovro Markovic, Stjepan Bogdan. Path Planning with Potential Field-Based Obstacle Avoidance in a 3D Environment by an Unmanned Aerial Vehicle. cs.RO, 2023. https://arxiv.org/abs/2306.16276v1

[ref_029] Himanshu, Jinraj V Pushpangathan, Harikumar Kandath. RRT and Velocity Obstacles-based motion planning for Unmanned Aircraft Systems Traffic Management (UTM). cs.RO, 2023. https://arxiv.org/abs/2302.14543v1

[ref_030] Elias J. R. Freitas, Miri Weiss Cohen, Frederico G. Guimarães, Luciano C. A. Pimenta. Online path planning for kinematic-constrained UAVs in a dynamic environment based on a Differential Evolution algorithm. cs.RO, 2024. https://arxiv.org/abs/2410.18777v1
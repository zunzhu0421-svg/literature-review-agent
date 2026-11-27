# 深度学习在医学影像中的应用：文献综述



## 一、引言

深度学习在医学影像中的应用涉及算法设计、数据质量、任务评价与真实部署之间的联动。本综述以经过相关性筛选的30篇代表性论文为基础，按研究问题而不是按论文逐篇排列，重点比较方法演进、互补证据和仍待解决的约束。检索阶段保留不少于40篇候选文献，随后按连续相关性评分筛选30篇高相关论文，并将研究问题、方法、发现和局限性共同用于主题组织。



## 2、卷积与自配置分割框架

U-Net族和自配置框架构成二维、三维医学分割的稳定基线。

卷积式分割从二维U形结构演进到三维体数据与自配置训练。[ref_001]、[ref_002]、[ref_003]奠定编码器—解码器、Dice类目标和稀疏标注三维学习的基础；[ref_004]、[ref_005]、[ref_006]通过nnU-Net自动配置、注意力门控和嵌套跳跃连接改善任务适配与多尺度融合。共同贡献是把局部纹理和精确定位结合起来，而差异主要在人工设计与数据驱动配置之间。

这类模型在单一公开数据集上往往稳定，但性能仍受标注一致性、扫描协议和器官尺度影响。应优先开展跨中心外部验证，并报告小结构、病变边界和失败病例，而不是仅给出平均Dice。



## 3、Transformer与可扩展三维分割

注意力和Transformer扩展长程依赖建模，并探索精度、规模与效率平衡。

Transformer分割的演进重点是如何在体数据上兼顾全局依赖与计算成本。[ref_007]、[ref_008]、[ref_009]分别以混合编码器、纯Transformer体分割和高效三维结构建立基线；[ref_010]、[ref_011]、[ref_012]通过层次化窗口注意力、局部—全局交错机制和大规模全身CT训练扩展模型能力。它们共同说明全局上下文有利于复杂结构识别，但局部卷积先验与多尺度解码仍不可忽视。

主要风险包括显存开销、预训练数据偏差以及不同器官间性能不均衡。未来比较应同时报告参数量、推理时间、校准误差与跨设备泛化，避免仅凭单项精度判断模型优劣。



## 4、胸片诊断、数据与域偏移

大规模胸片与医学基准推动诊断模型，同时暴露标签噪声与外部泛化问题。

胸片诊断进展与数据基础设施密不可分。[ref_013]、[ref_014]、[ref_015]分别代表疾病识别模型、带不确定标签的数据集和大规模临床影像资源；[ref_016]、[ref_017]、[ref_018]补充医院级多标签基准、轻量多模态分类套件与领域专用预训练数据。模型性能提升既来自网络设计，也来自样本规模、标签生成规则和患者划分方式，因此数据证据必须与算法证据同时解释。

报告自动抽取标签会引入系统性噪声，医院、设备和人群差异又会造成域偏移。可靠评价需采用患者级划分、外部测试、亚组分析和不确定性校准，并明确数据许可及隐私边界。



## 5、视觉语言预训练与基础模型

图文对齐、提示式分割和多模态助手减少标注依赖，促进跨任务迁移。

视觉语言方法把医学影像从单任务监督学习推进到可迁移表征和交互式系统。[ref_019]、[ref_020]、[ref_021]展示配对图文对比学习、全局—局部对齐与非配对图文预训练；[ref_022]、[ref_023]、[ref_024]则扩展到提示式医学分割、千万级生物医学图文基础模型和指令微调多模态助手。共同点是利用文本提供语义监督，差异在于训练语料粒度、任务接口和生成能力。

基础模型并不自动等于临床可靠：语料偏差、幻觉、提示敏感性和隐私风险仍然突出。评价需要覆盖检索、分类、分割与开放问答，并用专家审查验证事实一致性和失败模式。



## 6、学习式医学影像配准

无监督可微配准与Transformer提升速度和长程建模，但仍需保证解剖合理性。

学习式配准从卷积位移场估计发展到长程注意力和结构增强。[ref_025]、[ref_026]、[ref_027]包括VoxelMorph框架、领域综述和无监督方法范围回顾，明确了速度优势与常见评价指标；[ref_028]、[ref_029]、[ref_030]通过ViT-V-Net、TransMorph和NestedMorph引入Transformer或嵌套注意力，以改善大形变和跨模态对应。方法演进显示，精度提升必须与形变拓扑、可逆性和不确定性共同约束。

仅提高重叠指标可能掩盖不合理折叠或局部解剖错误。后续研究应同时报告Dice、HD95、Jacobian折叠率、推理时间和跨模态稳定性，并通过临床下游任务验证配准是否真正有用。



## 总结与展望

现有研究已经形成从基础架构、任务专用方法到更具迁移能力系统的清晰路径。未来工作应优先加强跨数据集与跨场景验证，报告失败案例和资源消耗，并把安全、可解释性与复现性纳入同一评价框架。对于覆盖仍偏弱的子主题，系统会基于反思结果生成新的英文检索式，定向补充论文、去重后重新完成筛选、主题组织、关系分析和综述生成，从而形成可审计的闭环。

## 参考文献

[ref_001] Olaf Ronneberger, Philipp Fischer, Thomas Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. cs.CV, 2015. https://arxiv.org/abs/1505.04597

[ref_002] Fausto Milletari, Nassir Navab, Seyed-Ahmad Ahmadi. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. cs.CV, 2016. https://arxiv.org/abs/1606.04797

[ref_003] Özgün Çiçek, Ahmed Abdulkadir, Soeren Lienkamp, Thomas Brox, Olaf Ronneberger. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. cs.CV, 2016. https://arxiv.org/abs/1606.06650

[ref_004] Fabian Isensee, Jens Petersen, Simon Kohl, Paul Jaeger, Klaus Maier-Hein. nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation. cs.CV, 2018. https://arxiv.org/abs/1809.10486

[ref_005] Ozan Oktay, Jo Schlemper, Loic Le Folgoc, Matthew Lee, Mattias Heinrich. Attention U-Net: Learning Where to Look for the Pancreas. cs.CV, 2018. https://arxiv.org/abs/1804.03999

[ref_006] Zongwei Zhou, Md Mahfuzur Rahman Siddiquee, Nima Tajbakhsh, Jianming Liang. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. cs.CV, 2018. https://arxiv.org/abs/1807.10165

[ref_007] Jieneng Chen, Yongyi Lu, Qihang Yu, Xiangde Luo, Yuyin Zhou. TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. cs.CV, 2021. https://arxiv.org/abs/2102.04306

[ref_008] Ali Hatamizadeh, Yucheng Tang, Vishwesh Nath, Dong Yang, Andriy Myronenko. UNETR: Transformers for 3D Medical Image Segmentation. cs.CV, 2021. https://arxiv.org/abs/2103.10504

[ref_009] Abdelrahman Shaker, Muhammad Maaz, Hanoona Rasheed, Salman Khan, Fahad Khan. UNETR++: Delving into Efficient and Accurate 3D Medical Image Segmentation. cs.CV, 2022. https://arxiv.org/abs/2212.04497

[ref_010] Ali Hatamizadeh, Vishwesh Nath, Yucheng Tang, Dong Yang, Holger Roth, Daguang Xu. Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images. cs.CV, 2022. https://arxiv.org/abs/2201.01266

[ref_011] Hong-Yu Zhou, Jiansen Guo, Yinghao Zhang, Lequan Yu, Liansheng Wang, Yizhou Yu. nnFormer: Interleaved Transformer for Volumetric Segmentation. cs.CV, 2021. https://arxiv.org/abs/2109.03201

[ref_012] Jakob Wasserthal, Hanns-Christian Breit, Manfred T. Meyer, Maurice Pradella, Daniel Hinck, Alexander W. Sauter, Tobias Heye, Daniel Boll, Joshy Cyriac, Shan Yang, Michael Bach, Martin Segeroth. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. cs.CV, 2022. https://arxiv.org/abs/2208.05868

[ref_013] Pranav Rajpurkar, Jeremy Irvin, Kaylie Zhu, Brandon Yang, Hershel Mehta. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. cs.CV, 2017. https://arxiv.org/abs/1711.05225

[ref_014] Jeremy Irvin, Pranav Rajpurkar, Michael Ko, Yifan Yu, Silviana Ciurea-Ilcus. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. cs.CV, 2019. https://arxiv.org/abs/1901.07031

[ref_015] Alistair Johnson, Tom Pollard, Seth Berkowitz, Nathaniel Greenbaum, Matthew Lungren. MIMIC-CXR: A Large Publicly Available Database of Labeled Chest Radiographs. cs.CV, 2019. https://arxiv.org/abs/1901.07042

[ref_016] Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. cs.CV, 2017. https://arxiv.org/abs/1705.02315

[ref_017] Jiancheng Yang, Rui Shi, Donglai Wei, Zequan Liu, Lin Zhao, Bilian Ke, Hanspeter Pfister, Bingbing Ni. MedMNIST v2 -- A large-scale lightweight benchmark for 2D and 3D biomedical image classification. cs.CV, 2021. https://arxiv.org/abs/2110.14795

[ref_018] Xiaosong Mei, Zelong Liu, Philip Robson, Brett Marinelli, Mingqian Huang. RadImageNet: An Open Radiologic Deep Learning Research Dataset for Effective Transfer Learning. cs.CV, 2021. https://arxiv.org/abs/2111.14269

[ref_019] Yuhao Zhang, Hang Jiang, Yuan Miura, Christopher Manning, Curtis Langlotz. Contrastive Learning of Medical Visual Representations from Paired Images and Text. cs.CV, 2020. https://arxiv.org/abs/2010.00747

[ref_020] Shih-Cheng Huang, Liyue Shen, Matthew Lungren, Serena Yeung. GLoRIA: A Multimodal Global-Local Representation Learning Framework for Label-efficient Medical Image Recognition. cs.CV, 2020. https://arxiv.org/abs/2012.13963

[ref_021] Zifeng Wang, Zhenbang Wu, Dinesh Agarwal, Jimeng Sun. MedCLIP: Contrastive Learning from Unpaired Medical Images and Text. cs.CV, 2022. https://arxiv.org/abs/2210.10163

[ref_022] Jun Ma, Yuting He, Feifei Li, Lin Han, Chenyu You. Segment Anything in Medical Images. cs.CV, 2023. https://arxiv.org/abs/2304.12306

[ref_023] Sheng Zhang, Yanbo Xu, Naoto Usuyama, Hanwen Xu, Jaspreet Bagga, Robert Tinn, Tristan Naumann, Hoifung Poon. BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs. cs.CV, 2023. https://arxiv.org/abs/2303.00915

[ref_024] Chunyuan Li, Cliff Wong, Sheng Zhang, Naoto Usuyama, Haotian Liu, Jianwei Yang, Tristan Naumann, Hoifung Poon, Jianfeng Gao. LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day. cs.CV, 2023. https://arxiv.org/abs/2306.00890

[ref_025] Guha Balakrishnan, Amy Zhao, Mert Sabuncu, John Guttag, Adrian Dalca. VoxelMorph: A Learning Framework for Deformable Medical Image Registration. cs.CV, 2018. https://arxiv.org/abs/1809.05231

[ref_026] Grant Haskins, Uwe Kruger, Pingkun Yan. Deep Learning in Medical Image Registration: A Survey. cs.CV, 2019. https://arxiv.org/abs/1903.02026

[ref_027] Saeed Abbasi, Mina Tavakoli, Reza Safdari. Medical Image Registration Using Unsupervised Deep Neural Network: A Scoping Review. cs.CV, 2022. https://arxiv.org/abs/2208.01825

[ref_028] Junyu Chen, Yufan He, Eric C. Frey, Ye Li, Yong Du. ViT-V-Net: Vision Transformer for Unsupervised Volumetric Medical Image Registration. cs.CV, 2021. https://arxiv.org/abs/2104.06468

[ref_029] Junyu Chen, Eric C. Frey, Yufan He, William P. Segars, Ye Li, Yong Du. TransMorph: Transformer for unsupervised medical image registration. cs.CV, 2021. https://arxiv.org/abs/2111.10480

[ref_030] Gurucharan Marthi Krishna Kumar, Janine Mendola, Amir Shmuel. NestedMorph: Enhancing Deformable Medical Image Registration with Nested Attention Mechanisms. eess.IV, 2024. https://arxiv.org/abs/2410.02550
# SparrowRecSys
SparrowRecSys是一个电影推荐系统，名字SparrowRecSys（麻雀推荐系统），取自“麻雀虽小，五脏俱全”之意。项目是一个基于maven的混合语言项目，同时包含了TensorFlow，Spark，Jetty Server等推荐系统的不同模块。希望你能够利用SparrowRecSys进行推荐系统的学习，并有机会一起完善它。

## 基于SparrowRecSys的实践课程
受极客时间邀请开设 [深度学习推荐系统实战](http://gk.link/a/10lyE) 课程，详细讲解了SparrowRecSys的所有技术细节，覆盖了深度学习模型结构，模型训练，特征工程，模型评估，模型线上服务及推荐服务器内部逻辑等模块。

## 环境要求
* Java 8
* Scala 2.11
* Python 3.6+
* TensorFlow 2.0+

## 快速开始
将项目用IntelliJ打开后，找到`RecSysServer`，右键点选`Run`，然后在浏览器中输入`http://localhost:6010/`即可看到推荐系统的前端效果。

## 项目数据
项目数据来源于开源电影数据集[MovieLens](https://grouplens.org/datasets/movielens/)，项目自带数据集对MovieLens数据集进行了精简，仅保留1000部电影和相关评论、用户数据。全量数据集请到MovieLens官方网站进行下载，推荐使用MovieLens 20M Dataset。

## SparrowRecSys技术架构
SparrowRecSys技术架构遵循经典的工业级深度学习推荐系统架构，包括了离线数据处理、模型训练、近线的流处理、线上模型服务、前端推荐结果显示等多个模块。以下是SparrowRecSys的架构图：
![alt text](https://github.com/wzhe06/SparrowRecSys/raw/master/docs/sparrowrecsysarch.png)

## SparrowRecSys实现的深度学习模型
* Word2vec (Item2vec)
* DeepWalk (Random Walk based Graph Embedding)
* Embedding MLP
* Wide&Deep
* Nerual CF
* Two Towers
* DeepFM
* DIN(Deep Interest Network)

## 相关论文
* [[FFM] Field-aware Factorization Machines for CTR Prediction (Criteo 2016)](https://github.com/wzhe06/Ad-papers/blob/master/Classic%20CTR%20Prediction/%5BFFM%5D%20Field-aware%20Factorization%20Machines%20for%20CTR%20Prediction%20%28Criteo%202016%29.pdf) <br />
* [[GBDT+LR] Practical Lessons from Predicting Clicks on Ads at Facebook (Facebook 2014)](https://github.com/wzhe06/Ad-papers/blob/master/Classic%20CTR%20Prediction/%5BGBDT%2BLR%5D%20Practical%20Lessons%20from%20Predicting%20Clicks%20on%20Ads%20at%20Facebook%20%28Facebook%202014%29.pdf) <br />
* [[PS-PLM] Learning Piece-wise Linear Models from Large Scale Data for Ad Click Prediction (Alibaba 2017)](https://github.com/wzhe06/Ad-papers/blob/master/Classic%20CTR%20Prediction/%5BPS-PLM%5D%20Learning%20Piece-wise%20Linear%20Models%20from%20Large%20Scale%20Data%20for%20Ad%20Click%20Prediction%20%28Alibaba%202017%29.pdf) <br />
* [[FM] Fast Context-aware Recommendations with Factorization Machines (UKON 2011)](https://github.com/wzhe06/Ad-papers/blob/master/Classic%20CTR%20Prediction/%5BFM%5D%20Fast%20Context-aware%20Recommendations%20with%20Factorization%20Machines%20%28UKON%202011%29.pdf) <br />
* [[DCN] Deep & Cross Network for Ad Click Predictions (Stanford 2017)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDCN%5D%20Deep%20%26%20Cross%20Network%20for%20Ad%20Click%20Predictions%20%28Stanford%202017%29.pdf) <br />
* [[Deep Crossing] Deep Crossing - Web-Scale Modeling without Manually Crafted Combinatorial Features (Microsoft 2016)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDeep%20Crossing%5D%20Deep%20Crossing%20-%20Web-Scale%20Modeling%20without%20Manually%20Crafted%20Combinatorial%20Features%20%28Microsoft%202016%29.pdf) <br />
* [[PNN] Product-based Neural Networks for User Response Prediction (SJTU 2016)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BPNN%5D%20Product-based%20Neural%20Networks%20for%20User%20Response%20Prediction%20%28SJTU%202016%29.pdf) <br />
* [[DIN] Deep Interest Network for Click-Through Rate Prediction (Alibaba 2018)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDIN%5D%20Deep%20Interest%20Network%20for%20Click-Through%20Rate%20Prediction%20%28Alibaba%202018%29.pdf) <br />
* [[ESMM] Entire Space Multi-Task Model - An Effective Approach for Estimating Post-Click Conversion Rate (Alibaba 2018)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BESMM%5D%20Entire%20Space%20Multi-Task%20Model%20-%20An%20Effective%20Approach%20for%20Estimating%20Post-Click%20Conversion%20Rate%20%28Alibaba%202018%29.pdf) <br />
* [[Wide & Deep] Wide & Deep Learning for Recommender Systems (Google 2016)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BWide%20%26%20Deep%5D%20Wide%20%26%20Deep%20Learning%20for%20Recommender%20Systems%20%28Google%202016%29.pdf) <br />
* [[xDeepFM] xDeepFM - Combining Explicit and Implicit Feature Interactions for Recommender Systems (USTC 2018)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BxDeepFM%5D%20xDeepFM%20-%20Combining%20Explicit%20and%20Implicit%20Feature%20Interactions%20for%20Recommender%20Systems%20%28USTC%202018%29.pdf) <br />
* [[Image CTR] Image Matters - Visually modeling user behaviors using Advanced Model Server (Alibaba 2018)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BImage%20CTR%5D%20Image%20Matters%20-%20Visually%20modeling%20user%20behaviors%20using%20Advanced%20Model%20Server%20%28Alibaba%202018%29.pdf) <br />
* [[AFM] Attentional Factorization Machines - Learning the Weight of Feature Interactions via Attention Networks (ZJU 2017)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BAFM%5D%20Attentional%20Factorization%20Machines%20-%20Learning%20the%20Weight%20of%20Feature%20Interactions%20via%20Attention%20Networks%20%28ZJU%202017%29.pdf) <br />
* [[DIEN] Deep Interest Evolution Network for Click-Through Rate Prediction (Alibaba 2019)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDIEN%5D%20Deep%20Interest%20Evolution%20Network%20for%20Click-Through%20Rate%20Prediction%20%28Alibaba%202019%29.pdf) <br />
* [[DSSM] Learning Deep Structured Semantic Models for Web Search using Clickthrough Data (UIUC 2013)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDSSM%5D%20Learning%20Deep%20Structured%20Semantic%20Models%20for%20Web%20Search%20using%20Clickthrough%20Data%20%28UIUC%202013%29.pdf) <br />
* [[FNN] Deep Learning over Multi-field Categorical Data (UCL 2016)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BFNN%5D%20Deep%20Learning%20over%20Multi-field%20Categorical%20Data%20%28UCL%202016%29.pdf) <br />
* [[DeepFM] A Factorization-Machine based Neural Network for CTR Prediction (HIT-Huawei 2017)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BDeepFM%5D%20A%20Factorization-Machine%20based%20Neural%20Network%20for%20CTR%20Prediction%20%28HIT-Huawei%202017%29.pdf) <br />
* [[NFM] Neural Factorization Machines for Sparse Predictive Analytics (NUS 2017)](https://github.com/wzhe06/Ad-papers/blob/master/Deep%20Learning%20CTR%20Prediction/%5BNFM%5D%20Neural%20Factorization%20Machines%20for%20Sparse%20Predictive%20Analytics%20%28NUS%202017%29.pdf) <br />

## 其他相关资源
* [Papers on Computational Advertising](https://github.com/wzhe06/Ad-papers) <br />
* [Papers on Recommender System](https://github.com/wzhe06/Ad-papers) <br />
* [CTR Model Based on Spark](https://github.com/wzhe06/SparkCTR) <br />

## 项目结构
- `src/main/java/com/sparrowrecsys/online/` 在线服务
  - `RecSysServer` 启动与路由，加载数据与模型版本 `src/main/java/com/sparrowrecsys/online/RecSysServer.java:80-110`
  - `service/ModelService` 模型版本列表、切换与状态接口 `src/main/java/com/sparrowrecsys/online/service/ModelService.java:31-103`
  - `recprocess/RecForYouProcess` 个性化推荐流程与打分 `src/main/java/com/sparrowrecsys/online/recprocess/RecForYouProcess.java:28-170`
  - `util/RedisDataMigrator` 迁移嵌入向量到 Redis、统计与前缀支持 `src/main/java/com/sparrowrecsys/online/util/RedisDataMigrator.java:20-176`
  - `datamanager/DataManager` 加载电影/用户/嵌入，支持版本前缀与文件兜底 `src/main/java/com/sparrowrecsys/online/datamanager/DataManager.java:55-165`
  - `config/ModelConfig` 模型版本枚举与当前版本 `src/main/java/com/sparrowrecsys/online/config/ModelConfig.java:8-60`
- `src/main/resources/webroot/` 前端页面与静态资源
  - `js/recsys.js` 模型切换与状态刷新、推荐加载 `src/main/resources/webroot/js/recsys.js:319-446`
- `src/main/java/com/sparrowrecsys/offline/` 离线/近线与训练代码（含新增成员文件）
  - `spark/embedding/Embedding.scala` Item2Vec 训练与LSH近邻
  - `spark/embedding/SimpleEmbeddingTrainer.scala` 简单嵌入训练
  - `spark/embedding/EmbeddingLargeDataset.scala` 大数据集嵌入训练
  - `spark/featureeng/*` 特征工程
  - `spark/model/CollaborativeFiltering.scala` 协同过滤
  - `evaluate/Evaluator.scala` 二分类评估（AUC等）
  - `nearline/flink/RealTimeFeature.java` 近线流式特征
  - `offline/compare/OfflineModelComparator.java` 离线版本对比（新增）
- 其他训练相关
  - `python_embedding/embedding_trainer.py` Python版 Item2Vec/图嵌入训练
  - `TFRecModel/` TensorFlow 推荐模型（保存/导出）
  - `RecPySpark/` PySpark 示例

## 模型版本与 Redis 集成
- 版本枚举与文件映射：`STANDARD/LARGE/MLP/DIN/DEEPFM` `src/main/java/com/sparrowrecsys/online/config/ModelConfig.java:8-33`
- 嵌入读取来源与数量：
  - 启动与切换：电影向量按版本前缀 `i2vEmb:{VERSION}:*` 读取，若为空则文件兜底；状态记录来源与数量 `src/main/java/com/sparrowrecsys/online/datamanager/DataManager.java:69-79, 147-157`
  - 用户向量按需：`uEmb:{VERSION}:{userId}` 缺失时按历史构建 `src/main/java/com/sparrowrecsys/online/recprocess/RecForYouProcess.java:39-79, 132-170`
- 前端切换与状态：
  - 切换接口：`/getmodel?action=switch&version=...`
  - 状态接口：`/getmodel?action=status` 显示来源/数量/版本 `src/main/java/com/sparrowrecsys/online/service/ModelService.java:91-103`
- 数据迁移工具：
  - 通用解析（CSV/冒号）、批量迁移所有版本：`migrate-all`，按前缀统计 `stats --movie-prefix ...` `src/main/java/com/sparrowrecsys/online/util/RedisDataMigrator.java:36-161`

## 离线性能指标比较
- 工具：`src/main/java/com/sparrowrecsys/offline/compare/OfflineModelComparator.java`
- 指标：P@K、R@K、NDCG@K、MAP@K、MRR@K、users、movieEmb、time
- K 值：默认 `5,10,20`；支持通过第一个参数自定义 K 列表（逗号分隔）
- 路径容错：优先 `target/classes/webroot/modeldata`，回退 `src/main/resources/webroot/modeldata`，缺失 `SKIPPED`
- 性能优化：最小堆选 Top-K，进度日志；可用 JVM 参数限制规模
  - `-Domc.userLimit=10000`、`-Domc.movieLimit=2000`
- 导出：默认输出到项目根目录 `offline_metrics.txt`；第4参数可自定义输出路径

## 快速开始（新版）
- 启动在线服务：运行 `RecSysServer`，浏览器访问 `http://localhost:6010/`
- 切换模型版本：首页模型选择框 + “切换模型”，状态栏显示来源/数量/版本
- 迁移到 Redis（可选）：运行 `RedisDataMigrator` 进行 `migrate-all` 或按版本迁移
- 离线对比：运行 `OfflineModelComparator`，查看终端与 `offline_metrics.txt` 输出

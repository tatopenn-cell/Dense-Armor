# Dense-Armor — Architecture

Map of `dense_armor`: it lets a person or an agent orient itself in the package without reading
every file. Update it whenever a module is added, moved or renamed.

## How to read it

1. `roles` — the base classes every estimator builds on: `Estimator`, `Classifier`,
   `Regressor`, `Transformer`, `AnomalyDetector`, `DriftDetector`, `Protected`, `Signal` and
   the other support classes.
2. `core` — the library: online learning, deep learning, signals, audio, graph ontology, finance, evaluation, robot control and infrastructure.
   (Before the names were swapped this folder was `utility` and the arming engine of item 6
   was `core`.)
   `online/` (`learn`, `optim`, `linear`, `timeseries`, `cluster`, `tree`, `forest`, `ensemble`,
   `bandit`, `active`, `facto`, `reco`, `rules`, `bayes`, `neighbors`, `multiclass`, `multioutput`,
   `proba`, `anomaly`, `drift`, `protect`), `deep/` (`neural`), `signals/` (`stream`, `stats`,
   `preprocessing`, `vision`, `datasets`), `robot/` (`control`), `evaluation/` (`evaluate`,
   `metrics`), `infrastructure/` (`compose`, `data`) and `finance/` (`schedule`, `pretrade`,
   `itch`, `ring`, `config`, `decision_log`, `feed`, `status`, `synthetic`, `demo`, `audit_db`, `fix_gateway`).
   The graph package is the folder `graph/`, beside these groups: `Graph`, spectrum and filters, `TypedGraph`, `ExecutionDAG`, `Provenance`, anomaly scores, `AdaCGP`. The audio section is the folder `audio/`, beside these groups: `Audio`, WAV, windows, STFT,
   generators, filters, NMF, pitch units and streams, in modules of their own. The old paths, for example `dense_armor.utility.bandit.ucb` or
   `dense_armor.utility.online.bandit.ucb`, still resolve to the same modules, and so do the old
   engine paths `dense_armor.core.engine` and the like (`_compat.py`).
3. `dynamics` — rigid-body dynamics from URDF.
4. `checks` — `check_estimator` and the robot checks.
5. `bridges` — optional bridges (LLM embeddings, and a bridge to existing online-learning
   libraries, scikit-learn, PyTorch and TensorFlow/Keras).
6. `utility` and `armor.py` — the signal-arming engine and its public class `Armor`.
7. `mcp_server` — the MCP tool adapter.
8. `ml` — the machine learning classes: they read a whole table with `fit`, family by family.

```mermaid
graph TD
    ROOT["dense_armor/__init__.py"]

    subgraph ROLES["1. roles/"]
        EST["Estimator, Classifier, Regressor, Transformer"]
        DET["AnomalyDetector, DriftDetector"]
        PROT["Protected, Signal"]
    end

    subgraph UTIL["2. core/"]
        STREAM["stream: iter_csv, iter_rosbag,<br/>merge_by_time, shuffle"]
        DATASETS["datasets: Casper, DriftStream,<br/>SyntheticArm"]
        COMPOSE["compose: Select, Discard,<br/>FuncTransformer"]
        PREPROC["preprocessing: RobustScaler, EWScaler,<br/>JointDerivatives, Tokenizer"]
        STATS["stats: RunningMoments,<br/>RollingMedian, DDSketch,<br/>OnlineGaussianMixture, StudentT,<br/>stable_var"]
        METRICS["metrics: Accuracy, RollingAUC,<br/>EventMetrics, R2Score"]
        EVAL["evaluate: progressive_val_score,<br/>evaluate_events, best_of"]
        LEARN["learn: OnlineGaussianNB,<br/>RecursiveLeastSquares,<br/>OnlinePlattScaling"]
        TREE["tree: HoeffdingTreeClassifier,<br/>MondrianForestClassifier,<br/>SGTRegressor"]
        CLUSTER["cluster: OnlineKMeans, DenStream"]
        ANOMALY["anomaly: HampelScorer,<br/>OnlineRobustMahalanobis,<br/>streamDD"]
        DRIFT["drift: CUSUMDriftDetector,<br/>ADWIN, KSWIN, PageHinkley"]
        PROTECT["protect: classify_segments,<br/>healing_filter, Orca"]
        VISION["vision: VideoFileStream, FrameFeatures,<br/>MotionEnergy, MovingObjectTracker,<br/>PatchFeatures, PatchMemory"]
        CONTROL["control: cbf_safety_filter,<br/>quintic_trajectory"]
        BAYES["bayes: MultinomialNB, BernoulliNB,<br/>ComplementNB, CategoricalNB"]
        LINEAR["linear: LinearRegression,<br/>LogisticRegression,<br/>BayesianLinearRegression"]
        MULTI["multiclass, multioutput:<br/>OneVsRestClassifier,<br/>ClassifierChain"]
        NEIGH["neighbors: KNNClassifier,<br/>KNNRegressor"]
        OPTIM["optim: SGD, AdaGrad, Adam, AdamW,<br/>FTRLProximal, OnlineNewtonStep"]
        PROBA["proba: Beta, Gaussian,<br/>Multinomial"]
        RULES["rules: AMRulesRegressor"]
        TSERIES["timeseries: OnlineAR,<br/>KalmanFilter, GARCH11,<br/>CycleResidual"]
        FOREST["forest: AdaptiveRandomForestClassifier,<br/>AggregatedMondrianForestClassifier,<br/>OnlineExtraTreesRegressor"]
        ENSEMBLE["ensemble: OnlineBaggingClassifier,<br/>OnlineBoostingClassifier,<br/>ExponentiallyWeightedAverageRegressor"]
        BANDIT["bandit: EpsilonGreedy, UCB1,<br/>ThompsonSampling, LinUCBDisjoint"]
        ACTIVE["active: FixedUncertainty,<br/>VariableUncertainty"]
        FACTO["facto: FMRegressor, FFMRegressor,<br/>FwFMRegressor, HOFMRegressor"]
        RECO["reco: Baseline, BiasedMF, FunkMF"]
        AUDIO["audio: Audio, AudioInput, Biquad,<br/>YIN, StreamingSTFT, Compressor"]
        GRAPH["graph: Graph, TypedGraph,<br/>ExecutionDAG, Provenance,<br/>AdaCGP, SpectralFilter"]
        NEURAL["neural: Dense, Sequential, Conv2D,<br/>LSTM, MultiHeadSelfAttention,<br/>RMSNorm, GLUFeedForward,<br/>TransformerDecoderBlock,<br/>RotaryDecoder, generate,<br/>Trainer"]
    end

    subgraph DYN["3. dynamics/"]
        RBM["RigidBodyModel"]
        CBFC["passivity_cbf_controller,<br/>six_dof_pbc_cbf_controller"]
    end

    subgraph CHECKS["4. checks/"]
        CE["check_estimator"]
        RC["check_step_is_pure,<br/>check_p99_within_budget,<br/>check_memory_growth_bounded"]
    end

    subgraph BRIDGES["5. bridges/"]
        LLM["LLMEmbeddingClassifier"]
        RIV["to_river, from_river"]
        SKB["SklearnClassifier, Regressor,<br/>Transformer, from_sklearn"]
        TCH["from_torch, to_torch"]
        TFB["from_keras, to_tf"]
    end

    subgraph CORE["6. utility/ and armor.py"]
        ARM["Armor"]
        HYB["hybrid_filter,<br/>AdaptiveSignalStabilizer"]
    end

    subgraph MCP["7. mcp_server/"]
        MTOOLS["dense_armor_clean_signal,<br/>dense_armor_detect_anomalies,<br/>dense_armor_heal_series"]
    end

    subgraph ML["8. ml/"]
        MLC["stats, preprocessing, linear, bayes,<br/>tree, forest, ensemble, anomaly,<br/>drift, vision"]
    end

    UTIL --> ROLES
    ML --> ROLES
    CHECKS --> ROLES
    PROTECT --> DET
    DATASETS --> RBM
```

## 1. roles

| file | public names | what it is |
|---|---|---|
| `_util.py` | `accepts_kwarg`, `call_with_t`, `as_dict` | helpers shared by the role classes; `as_dict` turns a numeric one-dimensional array, list or tuple into `{"f0": ...}` |
| `agents.py` | `schema`, `call_json` | schema and dispatch of JSON calls |
| `anomaly_detector.py` | `AnomalyDetector`, `AnomalyGate` | base anomaly detector (`score_one`: high = anomalous; `score_is_inverted = False` unless a subclass breaks that, see 1.3) and its gate |
| `classifier.py` | `Classifier` | base class for supervised classifiers |
| `drift_detector.py` | `DriftDetector` | base class for drift detectors |
| `estimator.py` | `Estimator` | root estimator with pipeline composition; its stream methods receive arrays through `as_dict`, except in the classes with `_arrays_as_given` |
| `physics.py` | `UnitSpec`, `unit_spec_of`, `UnitCheckedPipeline`, `JointLimits`, `limits_from_urdf`, `PhysicalLimitsGuard` | unit specification and joint-limit helpers |
| `protection.py` | `Protected` | wrapper that skips learning on flagged samples |
| `realtime.py` | `ProfileResult`, `profile`, `RealtimePipeline`, `PureEW` | latency profile and real-time pipeline |
| `regressor.py` | `Regressor` | base class for supervised regressors |
| `root.py` | `InconsistentVersionWarning`, `Root` | root of the estimator stack, with the entry point `fit` that feeds a whole dataset to `learn_one` |
| `safety.py` | `Health`, `HealthMonitor`, `SafeEstimator` | health monitor and safe wrapper |
| `signal.py` | `Signal`, `SignalBatch` | `Signal`: dict-like one-sample reading with units and timestamp. `SignalBatch`: ``n`` samples of ``d`` channels for code that works on vectors; it is not a dict, `row(i)` gives a `Signal`, and a batch with zero rows is valid (`t` is `None`) |
| `transformer.py` | `Transformer`, `TransformerSupervised` | base classes for transformers |
| `uncertainty.py` | `Estimate`, `AdaptiveConformalRegressor`, `OnlinePlattScaling` (resolved lazily from `core/online/learn` by a module `__getattr__`, see 1.4) | prediction estimate and conformal regressor; `budget_s` and `memory_class` are read from the wrapped model |
| `wrapper.py` | `ModelWrapper` | delegation wrapper |

### 1.1 Method contracts

Every estimator is a `Root` (`get_params`, `set_params`, `clone`, `mutate`, `state_dict`, `load_state_dict`, `describe`, and `fit`, which feeds a whole dataset to `learn_one`). The role decides the methods:

| role | learns with | answers with |
|---|---|---|
| `Classifier` | `learn_one(x, y, t=None)` | `predict_proba_one(x, t=None)` returns a dict; `predict_one(x, t=None)` returns `None` when that dict is empty |
| `Regressor` | `learn_one(x, y, t=None)` | `predict_one(x, t=None, return_std=False)` |
| `AnomalyDetector` | `learn_one(x, t=None)` | `score_one(x, t=None)` returns a float, high = anomalous |
| `DriftDetector` | `update(x, t=None)`, returns `self` | `drift_detected` is true only on the step where the drift fires |
| `Transformer` | `learn_one(x, t=None)` | `transform_one(x, t=None)` returns a dict |

`t` is the timestamp of the sample. A caller never passes it to a method that does not declare it: `call_with_t` (in `_util.py`) adds `t` only when the callable accepts it. The pipeline built with `|` (`_Pipeline` in `estimator.py`) forwards `t` to every `transform_one` and `learn_one` of its steps, and to the `predict_one` / `predict_proba_one` of the last one.

Arrays. In `learn_one`, `predict_one`, `predict_proba_one`, `score_one` and `transform_one` of a subclass of `Estimator`, a numeric one-dimensional array, list or tuple arrives as the dict `{"f0": v0, "f1": v1, ...}`; any other value arrives as it is. A class that reads arrays itself sets `_arrays_as_given = True` (`OnlineNetVector` and the video classes `Kinematics`, `MovingObjectTracker`, `DifferenceImage`, `FrameNormalizer`, `FalseColor`, `Overlay`, `FrameWindow`). A class that reads one feature sets `_one_number = True`: without `feature`, an array of several numbers is a `TypeError`.

### 1.2 Budget and memory

`budget_s` is the p99 latency, in seconds, of the public method that the role exposes for one sample (`learn_one` for an estimator, `transform_one` for a pure transformer). `memory_class` is `"O(1)"` or `"O(window)"`: a structure that grows has a finite cap. Both are class attributes of a leaf estimator and properties of a wrapper, which builds them from its parts with `sum_budgets` and `worst_memory_class` (`_util.py`):

| wrapper | `budget_s` | `memory_class` |
|---|---|---|
| `SafeEstimator` | 2 × model | that of the model |
| `AnomalyGate` | 2 × detector (one `score_one`, one `learn_one`) | that of the detector |
| `Protected` | model + detector (detector twice with `train_detector=True`) | the worst of the two |
| `_Pipeline`, `UnitCheckedPipeline` | 2 × each transformer, 1 × the last step | the worst of the steps |
| union and product of transformers (`a + b`, `a * b`) | `a` + `b` | the worst of the two |
| `AdaptiveConformalRegressor` | 2 × model (it calls `predict_one` and `learn_one`) + 5e-4 s | `"O(window)"` for a model of class `"O(1)"` or `"O(window)"` (the deque of residuals), `"unknown"` otherwise |

A part that declares no `budget_s` makes the total `None`, not a smaller number: a sum with a missing term would be too low. `RealtimePipeline` refuses a step with no budget while `require_budget` is `True` (the default). A part whose `memory_class` is anything but the two values makes the wrapper `"unknown"`.

### 1.3 Anomaly scores, gates and `Protected`

`AnomalyDetector.score_one` is high for an anomaly. A subclass that cannot honour this sets `score_is_inverted = True`; today only `ChauvenetScorer` does (its criterion rejects when the score is small, use its `is_outlier`). `AnomalyGate` and `Protected` raise `ValueError` in the constructor when the detector declares it. Any other code that thresholds `score_one` has to read the attribute itself.

`AnomalyGate.classify(score)` compares the score with `threshold`; a subclass that overrides `classify` decides by itself and needs no threshold. `Protected` decides whether a sample is flagged with the first rule that applies to the detector: `classify` of a gate, then `drift_detected` of a drift detector, then `score_one` above `threshold`. A drift detector is fed by `learn_one` only, once per sample, and `predict_one` and `score_one` read the flag it left. So the sample that triggers the drift is predicted normally and the next one is the first answered with `fallback`; the gate and the score rules judge the current sample instead.

### 1.4 Import direction

`core` and `ml` import `roles`; `roles` does not import them at module level. The one case that needed the opposite is `OnlinePlattScaling`: `core/online/learn/calibration.py` imports `Classifier` and `ModelWrapper` from `roles`, whose `__init__` imports `uncertainty`. `uncertainty.py` therefore resolves the name with a module `__getattr__` (PEP 562) and keeps a `TYPE_CHECKING` import for static tools; both import orders work.

## 2. core

The sections below follow the subpackages; the path of each one is
`core/<group>/<subpackage>`, with the group named in the list at the top.

### 2.1 stream

| file | public names | what it is |
|---|---|---|
| `array.py` | `iter_array` | array reader |
| `csv.py` | `iter_csv` | CSV reader with constant memory |
| `merge.py` | `merge_by_time` | k-way merge in time order |
| `rosbag.py` | `iter_rosbag` | ROS 1 and ROS 2 bag reader |
| `shuffle.py` | `shuffle` | bounded-buffer shuffle |
| `iodat.py` | `lodat` | Loads HDF5 and NetCDF datasets |

### 2.2 datasets

| file | public names | what it is |
|---|---|---|
| `casper.py` | `Casper` | CASPER UR3e joint stream |
| `drift_stream.py` | `DriftStream` | synthetic stream with concept drift |
| `synthetic_arm.py` | `SyntheticArm` | joint stream from a URDF with a fault |

### 2.3 compose

| file | public names | what it is |
|---|---|---|
| `func.py` | `FuncTransformer` | transformer from a user function |
| `select.py` | `Select`, `Discard` | keep or drop named channels |

### 2.4 preprocessing

| file | public names | what it is |
|---|---|---|
| `imbalance.py` | `QueueResampler` | queue-based resampler |
| `joints.py` | `JointDerivatives`, `JointPower` | joint derivatives and power |
| `scale.py` | `StandardScaler`, `EWScaler`, `RobustScaler`, `MinMaxScaler` | online scalers |
| `select.py` | `VarianceThreshold`, `SelectKBest` | feature selection |
| `text.py` | `Tokenizer`, `BagOfWords`, `TFIDF`, `FeatureHasher` | text transformers |
| `vectorizer.py` | `TextVectorizer` | Text vectorizer: a fixed vocabulary, TF-IDF, and batch or online fit |
| `text_input.py` | `TextInput` | One adapter that opens any Dense-Armor primitive to text |
| `metro.py` | `Metro` | Logarithmic scaler against underflow: `enc` projects a tiny value into a visible range, `dec` brings it back |

### 2.5 stats

| file | public names | what it is |
|---|---|---|
| `dependence.py` | `RunningCovariance`, `RunningCorrelation`, `RollingCovariance`, `RollingCorrelation`, `Autocorrelation` | covariance and correlation statistics |
| `mixture.py` | `OnlineGaussianMixture` | online Gaussian mixture with diagonal covariance |
| `moments.py` | `RunningMoments`, `RunningMomentsVector`, `EWStats` | moments and exponentially weighted statistics |
| `quantiles.py` | `DDSketch`, `TDigest` | quantile sketches |
| `robust.py` | `RollingMedian`, `RollingMAD`, `RollingIQR`, `RollingQuantile`, `RollingMedianVector` | robust rolling statistics |
| `shrinkage.py` | `OnlineShrinkageCovariance` | Online shrinkage covariance (Bodnar, Gupta and Parolya 2014) |
| `similarity.py` | `cosine_similarity`, `cosine_similarity_many`, `SparseCosineIndex` | Cosine similarity between score dicts |
| `sketches.py` | `CountMinSketch`, `HyperLogLog`, `BloomFilter`, `SpaceSaving` | streaming sketches |
| `stable.py` | `stable_var`, `stable_moments` | variance and moments that stay exact when the mean is far from zero (the kernel behind the `ml/` statistics) |
| `student_t.py` | `StudentT` | online Student-t location-scale estimator with fixed degrees of freedom |
| `sdft.py` | `SDFT` | Sliding discrete Fourier transform, one sample at a time |
| `skyline.py` | `Skyline` | Skyline of the points of a sliding window (Börzsönyi et al.; Tao and Papadias) |

### 2.6 metrics

| file | public names | what it is |
|---|---|---|
| `base.py` | `Metric` | base class for online metrics |
| `classification.py` | `Accuracy`, `Precision`, `Recall`, `FBeta`, `F1`, `BalancedAccuracy`, `CohenKappa`, `ConfusionMatrix`, `LogLoss`, `BrierScore` | classification metrics |
| `events.py` | `EventWindow`, `EventMetrics`, `PointAdjustedF1` | event metrics |
| `regression.py` | `MeanAbsoluteError`, `MeanSquaredError`, `RootMeanSquaredError`, `R2Score`, `IntervalCoverage`, `MeanIntervalWidth`, `GaussianNLL` | regression metrics |
| `roc_auc.py` | `RollingAUC` | rolling ROC-AUC |
| `rolling.py` | `Rolling` | rolling window over a metric |

### 2.7 evaluate

| file | public names | what it is |
|---|---|---|
| `events.py` | `evaluate_events` | event evaluation on a detector |
| `model_selection.py` | `OnlineModelSelection`, `best_of` | online model selection |
| `prequential.py` | `progressive_val_score`, `progressive_val_proba_score` | test-then-train evaluation |
| `diagnostic.py` | `diag` | Differential comparison of an original and a filtered signal: residual variance and fidelity |

### 2.8 learn

| file | public names | what it is |
|---|---|---|
| `calibration.py` | `OnlinePlattScaling` | online probability calibration |
| `metric_learning.py` | `MetricLearner`, `OASIS`, `LEGO`, `POLA`, `MetricKNNClassifier` | online metric learning |
| `online_classifiers.py` | `OnlineGaussianNB`, `OnlineSoftmaxRegression`, `DriftAdaptiveClassifier` | online classifiers |
| `online_dynamics.py` | `RecursiveLeastSquares`, `ResidualDynamicsLearner`, `DriftAwareResidualDynamicsLearner`, `write_minimal_urdf` | online dynamics learners |

### 2.9 tree

| file | public names | what it is |
|---|---|---|
| `adaptive.py` | `HoeffdingAdaptiveTreeClassifier` | adaptive Hoeffding tree |
| `batch.py` | `BatchDecisionTreeClassifier` | Batch decision tree (CART) for offline learning |
| `efdt.py` | `HoeffdingAnytimeTreeClassifier` | anytime Hoeffding tree |
| `fimt.py` | `FIMTDDRegressor` | FIMT-DD regression model tree, from Ikonomovska (2012) |
| `hoeffding.py` | `HoeffdingTreeClassifier` | Hoeffding tree |
| `hoeffding_regressor.py` | `HoeffdingTreeRegressor` | Hoeffding tree for regression; a leaf answers with the mean or a linear model (`leaf_prediction`) |
| `splitters.py` | | the split observers of the Hoeffding trees |
| `_stats.py` | | statistics helpers of the trees |
| `mondrian.py` | `MondrianForestRegressor`, `MondrianForestClassifier` | Mondrian forest |
| `sgt.py` | `SGTRegressor`, `SGTClassifier` | streaming gradient tree |

### 2.10 cluster

| file | public names | what it is |
|---|---|---|
| `_point.py` | | the vector of a sample, with the same features every time, shared by `DenStream` and `OnlineKMeans` |
| `denstream.py` | `DenStream` | density-based stream clustering |
| `kmeans.py` | `OnlineKMeans` | online k-means |

### 2.11 anomaly

| file | public names | what it is |
|---|---|---|
| `curvature.py` | `curvature` | curvature measure |
| `deviation.py` | `streamDS` | streaming deviation score |
| `filters.py` | `HampelScorer`, `TukeyScorer`, `ChauvenetScorer`, `SigmaClipScorer`, `HampelFilter` | outlier scorers and filter |
| `hst.py` | `HalfSpaceTrees` | Half-Space Trees for streaming anomaly detection |
| `_hst_core.py` | | the descent of the trees of `HalfSpaceTrees`, plain Python that can be compiled with Cython (see Outside the package) |
| `loda.py` | `LODA` | lightweight online detector of anomalies |
| `lof.py` | `LocalOutlierFactor` | local outlier factor over a sliding window |
| `mahalanobis.py` | `OnlineRobustMahalanobis` | robust Mahalanobis distance |
| `ocsvm.py` | `OneClassSGD` | one-class SVM by SGD on random Fourier features |
| `oiforest.py` | `OnlineIsolationForest` | online isolation forest |
| `one_sided.py` | `one_sided_upper_filter` | one-sided upper filter |
| `resonance_search.py` | `apply_fast_resonance`, `smoke_test` | resonance search |
| `robust_filters.py` | `chauvenet_criterion`, `tukey_fences`, `hampel_filter`, `sigma_clip`, `pressure_valve` | robust filters |
| `streaming.py` | `streamDD`, `MultistreamDD`, `class_seg_multi` | streaming deviation detectors |

### 2.12 drift

| file | public names | what it is |
|---|---|---|
| `adwin.py` | `ADWIN` | ADWIN drift detector |
| `_adwin_core.py` | | the window of `ADWIN` on flat arrays, plain Python that can be compiled with Cython (see Outside the package) |
| `bocpd.py` | `BayesianOnlineChangepoint` | Bayesian online changepoint detection (Adams and MacKay 2007) |
| `cusum.py` | `cusum_detector`, `one_sided_arl`, `two_sided_arl`, `detectability_report` | CUSUM detector and ARL helpers |
| `detector.py` | `CUSUMDriftDetector` | streaming CUSUM detector |
| `kswin.py` | `KSWIN` | KSWIN drift detector |
| `page_hinkley.py` | `PageHinkley` | Page-Hinkley drift detector |

### 2.13 protect

| file | public names | what it is |
|---|---|---|
| `arbiter.py` | `classify_segments`, `route_and_correct` | segment classification and routing |
| `healing.py` | `healing_filter` | healing filter |
| `orca.py` | `Orca` | Orca model |
| `stable_frame_filter.py` | `velocity_gated_stable_mask` | velocity-gated stable mask |
| `streaming_arbiter.py` | `StreamingArbiter`, `StreamingHealing` | streaming arbiter and healing |

### 2.14 vision

| file | public names | what it is |
|---|---|---|
| `adapters.py` | `TrackToSignal`, `FeatureToSignal` | video tracks and features turned into a Signal |
| `dense.py` | `DenseFlow`, `MotionMask` | dense optical flow (Horn-Schunck) and motion mask |
| `features.py` | `FrameFeatures` | per-frame features |
| `fusion.py` | `fuse_frames_joints`, `FrameJointFusion` | camera and joint streams fused in time, latency of the camera |
| `landmarks.py` | `LandmarkStream`, `LandmarkCleaner`, `Kinematics` | landmark streams, causal Hampel cleaning, angles and speeds |
| `motion.py` | `MotionEnergy`, `GlobalMotion` | motion energy and global shift by phase correlation |
| `patches.py` | `PatchFeatures`, `PatchMemory` | local patch features and patch memory |
| `quality.py` | `FrameQuality`, `Sync`, `EventFrame` | frame quality, clock offset between two streams, event frames |
| `reduce.py` | `RandomProjection`, `IncrementalPCA` | dimensionality reduction |
| `registration.py` | `Registration`, `Stabilizer`, `DifferenceImage` | registration, stabilisation and difference images |
| `robustness.py` | `FrameNormalizer` | frame normaliser for hard video (dark, flat, black or repeated frames) |
| `scene.py` | `SceneChange`, `FrameAnomaly` | scene change detection and frame anomaly |
| `streams.py` | `Frame`, `ArrayStream`, `ImageFolderStream`, `CameraStream`, `VideoStream`, `VideoFileStream`, `CubeStream` | frame streams |
| `tracking.py` | `MovingObjectTracker` | moving object tracker with a Kalman filter, no detector needed |
| `visualize.py` | `FalseColor`, `Overlay`, `VideoWriter` | false colour, overlays and the annotated video writer |
| `vocabulary.py` | `BagOfVisualWords` | bag of visual words |
| `window.py` | `FrameWindow` | sliding window of frames with streaming statistics |
| `video_input.py` | `VideoInput` | One adapter that opens any Dense-Armor primitive to video |

### 2.15 control

| file | public names | what it is |
|---|---|---|
| `cbf_filter.py` | `cbf_safety_filter`, `cbf_safety_filter_live`, `cbf_filtered_trajectory` | control-barrier-function safety filter |
| `kinematic_controller.py` | `kinematic_tracking_controller` | kinematic tracking |
| `rate_limiter.py` | `rate_limited_follower` | rate-limited follower |
| `trajectory.py` | `quintic_trajectory` | quintic trajectory |

### 2.16 bayes

| file | public names | what it is |
|---|---|---|
| `bernoulli.py` | `BernoulliNB` | Bernoulli naive Bayes with Laplace smoothing |
| `categorical.py` | `CategoricalNB` | categorical naive Bayes with Laplace smoothing |
| `complement.py` | `ComplementNB` | complement naive Bayes with Laplace smoothing |
| `multinomial.py` | `MultinomialNB` | multinomial naive Bayes with Laplace smoothing |

### 2.17 linear

| file | public names | what it is |
|---|---|---|
| `bayes.py` | `BayesianLinearRegression` | online Bayesian linear regression with a conjugate Gaussian prior |
| `glm.py` | `LinearRegression`, `LogisticRegression` | online linear and logistic regression |
| `payload.py` | `PayloadEstimator` | recursive least squares estimate of a point mass on a link |

### 2.18 multiclass

| file | public names | what it is |
|---|---|---|
| `multiclass.py` | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier` | one-vs-rest, one-vs-one and output-code multiclass wrappers |

### 2.19 multioutput

| file | public names | what it is |
|---|---|---|
| `multioutput.py` | `PerOutputClassifier`, `PerOutputRegressor`, `ClassifierChain`, `RegressorChain`, `ProbabilisticClassifierChain` | per-output models and chains for several targets |

### 2.20 neighbors

| file | public names | what it is |
|---|---|---|
| `knn.py` | `LazySearch`, `KNNClassifier`, `KNNRegressor` | k-nearest neighbours over a sliding window |

### 2.21 optim

| file | public names | what it is |
|---|---|---|
| `adagrad.py` | `AdaGrad` | AdaGrad with per-coordinate step sizes |
| `adam.py` | `Adam` | Adam with bias-corrected moments |
| `adamw.py` | `AdamW` | Adam with decoupled weight decay (Loshchilov and Hutter, Algorithm 2); `eta` scales the step and the decay |
| `ftrl.py` | `FTRLProximal` | FTRL-Proximal with L1 and L2 regularisation |
| `newton.py` | `OnlineNewtonStep` | online Newton step with a rank-one running Hessian |
| `rmsprop.py` | `RMSProp` | RMSProp with a running mean of the squared gradient |
| `sgd.py` | `SGD` | stochastic gradient descent with a fixed step, optional momentum and Nesterov |

### 2.22 proba

| file | public names | what it is |
|---|---|---|
| `beta.py` | `Beta` | Beta distribution with online update and revert |
| `gaussian.py` | `Gaussian` | univariate Gaussian updated with Welford's algorithm |
| `multinomial.py` | `Multinomial` | Dirichlet count model over K categories |

### 2.23 rules

| file | public names | what it is |
|---|---|---|
| `amrules.py` | `AMRulesRegressor` | adaptive model rules regressor (Duarte, Gama and Bifet) |

### 2.24 timeseries

| file | public names | what it is |
|---|---|---|
| `ar.py` | `OnlineAR`, `OnlineVAR` | online autoregressive models, univariate and vector |
| `cycle.py` | `CycleResidual` | cycle residual of a repetitive scalar stream |
| `garch.py` | `GARCH11` | GARCH(1,1) conditional variance, recursive, with fixed parameters |
| `kalman.py` | `KalmanFilter`, `VBAdaptiveKalman`, `InnovationAdaptiveKalman` | linear Kalman filter and two adaptive variants |

### 2.25 forest

| file | public names | what it is |
|---|---|---|
| `amf.py` | `AggregatedMondrianForestClassifier`, `AggregatedMondrianForestRegressor` | aggregated Mondrian forest, classifier and regressor (Mourtada et al.); restricted partition by default, a fixed box when `low` and `high` are given |
| `arf.py` | `SubspaceHoeffdingTree`, `AdaptiveRandomForestClassifier` | adaptive random forest and its subspace Hoeffding tree |
| `oxt.py` | `OnlineExtraTreesRegressor` | online extra trees regressor (Mastelini et al.) |

### 2.26 ensemble

| file | public names | what it is |
|---|---|---|
| `bagging.py` | `OnlineBaggingClassifier` | online bagging with a Poisson(1) resample |
| `boosting.py` | `OnlineBoostingClassifier` | online boosting (Oza and Russell) |
| `ewa.py` | `ExponentiallyWeightedAverageRegressor` | exponentially weighted average of regressors (Hedge) |
| `stacking.py` | `StackingClassifier` | stacking with a meta-model on the members' predictions |
| `voting.py` | `VotingClassifier` | hard or soft vote over a fixed list of classifiers |

### 2.27 bandit

| file | public names | what it is |
|---|---|---|
| `base.py` | `BanditPolicy` | base class of the policies: arms, `pull`, `update`, seed |
| `ucb.py` | `EpsilonGreedy`, `UCB1`, `UCB1Tuned` | epsilon-greedy, UCB1 and UCB1-Tuned (Auer, Cesa-Bianchi and Fischer) |
| `ts.py` | `ThompsonSampling` | Thompson sampling, Beta-Bernoulli and Gaussian (Chapelle and Li) |
| `bayes_ucb.py` | `BayesUCB` | Bayes-UCB, a quantile of the posterior as the index (Kaufmann, Cappe and Garivier) |
| `exp3.py` | `Exp3` | Exp3 for the non-stochastic bandit (Auer et al.) |
| `linucb.py` | `LinUCBDisjoint` | LinUCB with one linear model per arm (Li et al.) |
| `evaluate.py` | `offline_replay` | unbiased offline evaluation of a policy on logged data (Li et al.) |
| `robot.py` | `RobotKpSelector` | chooses the gain `kp` of the kinematic tracking controller with UCB1 on a robot stream |

### 2.28 active

| file | public names | what it is |
|---|---|---|
| `base.py` | `ActiveStrategy` | base class of the labelling strategies: `should_label`, labelling budget |
| `strategies.py` | `RandomStrategy`, `FixedUncertainty`, `VariableUncertainty`, `VariableRandomizedUncertainty` | random, fixed-threshold, variable-threshold and randomised-threshold uncertainty with a labelling budget (Zliobaite et al.) |

### 2.29 facto

| file | public names | what it is |
|---|---|---|
| `fm.py` | `FMRegressor`, `FMClassifier` | factorization machine with the `O(kn)` pairwise term (Rendle) |
| `ffm.py` | `FFMRegressor`, `FFMClassifier` | field-aware factorization machine, AdaGrad per coordinate (Juan et al.) |
| `fwfm.py` | `FwFMRegressor`, `FwFMClassifier` | field-weighted factorization machine (Pan et al.) |
| `hofm.py` | `HOFMRegressor`, `HOFMClassifier` | higher-order factorization machine, ANOVA kernel of degree `m` (Blondel et al.) |

### 2.30 reco

| file | public names | what it is |
|---|---|---|
| `reco.py` | `Baseline`, `BiasedMF`, `FunkMF` | global mean with biases, regularised matrix factorization with biases, and without (Paterek; Koren et al.); `rank` returns the items by predicted rating |

### 2.31 neural

Networks as layers with `forward`, `backward` and `params()`: parameters, initialisations, activations and losses, dense, normalisation, convolution, recurrent and attention layers, chains and architectures, the training loop, the optimizer-side pieces (gradient clipping, warmup schedules), online and background learners, encoders and decoders, with schedules and mini-batches. A layer joins a pipeline of `roles/` through `AsTransformer`.

| file | public names | what it is |
|---|---|---|
| `activations.py` | `relu_forward`, `relu_backward`, `prelu_forward`, `prelu_backward`, `sigmoid_forward`, `sigmoid_backward`, `tanh_forward`, `tanh_backward`, `softmax_forward`, `softmax_backward`, `Relu`, `PRelu`, `Sigmoid`, `Tanh`, `Softmax` | Activations with a forward and a backward, on a batch or one sample |
| `activations_more.py` | `gelu_forward`, `gelu_backward`, `gelu_approx_forward`, `gelu_approx_backward`, `silu_forward`, `silu_backward`, `elu_forward`, `elu_backward`, `leaky_relu_forward`, `leaky_relu_backward`, `softplus_forward`, `softplus_backward`, `GELU`, `SiLU`, `ELU`, `LeakyReLU`, `Softplus` | More activations: GELU, SiLU, ELU, LeakyReLU, Softplus |
| `adapter.py` | `AsTransformer` | A layer seen as a ``Transformer`` of the library |
| `attention.py` | `scaled_dot_product_attention`, `scaled_dot_product_attention_backward`, `sinusoidal_positions`, `MultiHeadSelfAttention`, `TransformerBlock` | Attention layers; `MultiHeadSelfAttention(..., rotary=True)` rotates queries and keys (also in the cached `step`, with the position offset); `init_static_cache` and `step_static` run one token against a key/value cache of fixed shape |
| `autoencoder.py` | `Autoencoder` | An autoencoder: an encoder, a decoder and the reconstruction error |
| `background.py` | `BackgroundLearner` | A background learner: the main program is never blocked |
| `batching.py` | `minibatches` | Mini-batch generator |
| `bidirectional.py` | `Bidirectional` | Bidirectional recurrent layer |
| `bottleneck.py` | `BottleneckFusion` | Bottleneck fusion: two streams exchange information through a few tokens |
| `chain.py` | `Sequential`, `Parallel` | Chains and branches of layers |
| `clip.py` | `clip_grad_norm` | Gradient clipping by global L2 norm |
| `consolidation/` | `__init__.py` re-exports the 7 names | Package (split from the former `consolidation.py`). |
| `consolidation/vq.py` | `VQMemory`, `PQMemory` | Vector quantisation (VQ-VAE, van den Oord 2017, Eq. 1-4 p. 3) and product quantisation (Jegou 2011). |
| `consolidation/tree.py` | `ResidualTree` | Residual tree over a `VQMemory`. |
| `consolidation/memory.py` | `LifecycleMemory`, `DualMemory`, `TheoreticalBound` | Lifecycle states, dual (fast + slow) memory, the theoretical bound. |
| `consolidation/archival.py` | `ArchivalMemory` | Archival memory: tree + lifecycle + dual memory together. |
| `continual.py` | `EWC`, `GEM`, `AGEM` | Continual-learning baselines: EWC, GEM, A-GEM |
| `compiled.py` | `make_step` | The compiled training step behind `Trainer(compile=True)`: one `jax.jit` step over forward, loss, backward and optimizer; models with `Dropout` or `BatchNorm` are refused |
| `conv.py` | `Conv1D`, `Conv2D`, `MaxPool1D`, `MaxPool2D`, `AvgPool1D`, `AvgPool2D`, `Flatten` | Convolution and pooling layers |
| `conv_more.py` | `Conv3D`, `DepthwiseConv2D`, `SeparableConv2D` | Three-dimensional, depthwise and separable convolutions |
| `convtranspose.py` | `ConvTranspose1D`, `ConvTranspose2D`, `Upsample1D`, `Upsample2D` | Transposed convolutions and nearest-neighbour upsampling |
| `cross_attention.py` | `MultiHeadCrossAttention` | Cross-attention: queries from one stream, keys and values from another |
| `decoder.py` | `TransformerDecoderBlock` | Decoder block (Vaswani et al., post-norm): causal self-attention, optional cross-attention over a memory (then `backward` returns `(dx, dmemory)`), feed-forward |
| `gated_attention.py` | `GatedCrossAttention` | A gate on a signal: look at the other stream only when it matters |
| `generative_replay.py` | `DeepGenerativeReplay` | Deep generative replay (Shin et al. 2017) |
| `generate.py` | `generate` | Greedy or sampled generation from a causal language model, capped at `max_len`; a model with `init_static_cache` and `step_compiled` (`RotaryDecoder`) runs one token at a time against a static key/value cache, any other model re-runs the whole prefix |
| `glu.py` | `GLUFeedForward` | Gated feed-forward of Shazeer 2020: GLU, GEGLU or SwiGLU (Eq. 4-6) |
| `gradcheck.py` | `gradcheck` | Gradient check against central finite differences |
| `hedge.py` | `HedgeNetClassifier` | Hedge Backpropagation (Sahoo et al. 2018) |
| `init.py` | `fan_in`, `he_normal`, `xavier_normal`, `zeros_bias`, `glorot_uniform` | He and Xavier initialisations for rectifier networks |
| `latent_attention.py` | `LatentCrossAttention` | Latent cross-attention: read an input of any length into a fixed set of latents |
| `layers.py` | `dense_forward`, `dense_backward`, `Dense`, `Embedding`, `Dropout`, `Residual` | Dense, Embedding, Dropout, Residual |
| `losses.py` | `mse_forward`, `mse_backward`, `softmax_cross_entropy_forward`, `softmax_cross_entropy_backward`, `bce_with_logits_forward`, `bce_with_logits_backward`, `MSE`, `SoftmaxCrossEntropy`, `BCEWithLogits`, `huber_forward`, `huber_backward`, `Huber` | Losses with a forward and a backward, on a batch |
| `losses_lm.py` | `NextTokenLoss`, `perplexity` | Next-token cross-entropy with `ignore_index=-100`, safe under `jax.jit`, and the perplexity |
| `losses_more.py` | `l1_forward`, `l1_backward`, `label_smoothing_ce_forward`, `label_smoothing_ce_backward`, `kldiv_forward`, `kldiv_backward`, `hinge_forward`, `hinge_backward`, `focal_forward`, `focal_backward`, `L1Loss`, `LabelSmoothingCE`, `KLDivLoss`, `HingeLoss`, `FocalLoss` | More losses: L1, label-smoothed cross-entropy, KL divergence, hinge, focal |
| `matryoshka.py` | `MatryoshkaLoss` | The Matryoshka Representation Learning loss of Kusupati et al. 2022 |
| `moe.py` | `forward_pure`, `SparseMoE` | Sparse mixture of experts, dispatched in JAX |
| `models.py` | `mlp`, `resnet_mlp`, `LastStep`, `MeanOverTime`, `AddPositions`, `cnn`, `recurrent_net`, `transformer_encoder`, `transformer_decoder` | standard architectures (MLP, residual MLP, CNN, recurrent net, transformer encoder, causal transformer decoder with an optional tied output head) and the small layers that join them to a head |
| `rotary_decoder.py` | `RotaryDecoderBlock`, `RotaryDecoder`, `rotary_decoder` | A causal language model with RMSNorm, rotary causal attention and a SwiGLU feed-forward (pre-norm); `remat=True` recomputes the activations in `backward`; `step_static` is the step with the static cache used by `generate` |
| `norm.py` | `BatchNorm`, `LayerNorm` | BatchNorm and LayerNorm, with a forward and a backward |
| `norm_more.py` | `GroupNorm`, `InstanceNorm` | GroupNorm and InstanceNorm |
| `norm_rms.py` | `RMSNorm` | Root-mean-square normalisation of Zhang and Sennrich (Eq. 4), without mean or bias |
| `online.py` | `OnlineNetRegressor`, `OnlineNetClassifier` | Online estimators of a network: one sample at a time |
| `online_autoencoder.py` | `OnlineAutoencoder` | An autoencoder trained online, used as an anomaly detector |
| `online_vector.py` | `OnlineNetVector` | Online learner for vector targets |
| `params.py` | `Param` | A parameter that holds its gradient, and the update through an optimizer |
| `positions.py` | `LearnedPositions` | The learned positional embedding |
| `quantize.py` | `VectorQuantizer` | The vector quantizer of van den Oord et al. 2017 |
| `recurrent.py` | `RNN`, `GRU`, `LSTM` | Recurrent layers |
| `rotary.py` | `rotary_angles`, `apply_rotary`, `apply_rotary_transpose` | Rotary position embedding of Su et al. (Eq. 14-16, 34): adjacent pairs rotated, base 10000 |
| `schedules.py` | `ConstantLR`, `StepLR`, `CosineWarmRestarts` | Learning-rate schedules |
| `schedules_more.py` | `LinearWarmup`, `NoamSchedule` | Learning-rate schedules with warmup |
| `seq2seq.py` | `Seq2Seq` | A fixed-horizon sequence encoder and decoder |
| `test_time.py` | `TestTimeCompute` | Test-time compute: generate candidates and pick the best |
| `trainer.py` | `Trainer` | The standard training loop |
| `stream.py` | `DataStream` | A data stream that serves batches without loading the dataset |
| `data_parallel.py` | `linear_scaling` | Linear scaling of the learning rate for data-parallel training |

Notes on the network files: `Embedding` in `layers.py` skips its range check on ids under `jax.jit`; `Trainer(compile=True)` builds its step with `compiled.py`; `decoder.py`, `generate.py`, `losses_lm.py` and the `transformer_decoder` builder form the language-model path (token embedding, sinusoidal positions, decoder blocks, final layer norm, head).

### 2.32 data

| file | public names | what it is |
|---|---|---|
| `shared.py` | `SharedArray`, `SharedStrings`, `SharedList`, `SharedDict`, `to_shared` | Objects placed in shared memory, so that several processes read one copy |

Internal helpers, not public: `core/_validation.py` (`as_dict`, `is_number`, `finite_row`, the three checks shared by several modules), `core/online/ensemble/_common.py` (`as_dict`, `finite`, `new_member`) and `core/online/facto/_common.py` (helpers of the factorization machines).

### 2.33 audio

Path: `core/audio/`, beside the seven groups. Sound as a value (`Audio`), the primitives that read, make, filter and measure it, and one adapter, `AudioInput`, that gives a block of sound to any estimator, detector, scaler or filter of the library. Guide: [Audio](docs/audio/index.md).

| file | public names | what it is |
|---|---|---|
| `_state.py` |  | A ``Root`` whose ``state_dict`` also holds the private attributes named in ``_state_attrs`` |
| `adapter.py` | `AudioInput`, `run_channels`, `run_estimators` | One adapter that opens any Dense-Armor primitive to sound |
| `allpole.py` | `AllPole`, `reflection_to_lpc` | The all-pole filter and the reflection coefficients that make it stable |
| `biquad.py` | `Biquad`, `bandpass`, `highpass`, `highshelf`, `lowpass`, `lowshelf`, `notch`, `peaking` | Biquad filters: the coefficient formulas of the Audio EQ Cookbook and a Direct Form 1 filter |
| `blamp.py` | `blamp_residual`, `hard_clip_blamp`, `triangle_blamp` | Four-point polyBLAMP: an alias-reduced triangle wave and hard clipping |
| `clipping.py` | `hard_clip` | Hard clipping |
| `diff_filter.py` | `JaxBiquad`, `jax_allpole_time_varying`, `jax_biquad`, `jax_lowpass` | Differentiable filters in JAX: the cookbook low-pass, a biquad layer, a time-varying all-pole filter |
| `dynamics.py` | `Compressor`, `Limiter`, `SoftClip`, `gain_curve` | Dynamics: a compressor, a lookahead limiter and a soft clipper with oversampling |
| `envelope.py` | `envelope_follower`, `hilbert` | The analytic signal and an envelope follower with attack and release |
| `events.py` | `detect_events` | From a sound to an alarm: block features, a causal Hampel score and a drift detector |
| `features.py` | `AudioFeatures` | Frame features: the magnitude spectrum of a block in a few bands |
| `fir.py` | `FIR`, `DelayLine`, `convolve` | Convolution, the FIR filter and the delay line |
| `fourier.py` | `StreamingSTFT`, `cola_ok`, `istft`, `stft` | Short-time Fourier transform, its inverse by overlap-add, and a streaming form |
| `generators.py` | `ADSR`, `KarplusStrong`, `Oscillator`, `pink_noise`, `plucked_string`, `white_noise` | Oscillators, white noise and the Karplus-Strong plucked string |
| `modulation.py` | `Chorus`, `Phaser` | Modulation effects: a chorus (a delay modulated by an LFO) and a phaser (all-passes swept by an LFO) |
| `nmf.py` | `nmf`, `separate` | Non-negative matrix factorisation with multiplicative updates, and source separation |
| `onset.py` | `onset_detect` | Onset detection: the spectral flux and a peak picker |
| `perceptual.py` | `hz_to_mel`, `mel_filterbank`, `mel_spectrogram`, `mel_to_hz`, `mfcc` | Perceptual analysis: the mel scale, the mel filterbank, the mel spectrogram and the MFCC |
| `pitch.py` | `YIN`, `cmndf`, `yin_f0` | Fundamental frequency by the YIN method: the difference function and its normalisation |
| `pitch_units.py` | `cents_to_freq`, `freq_to_cents`, `freq_to_note`, `note_to_freq` | Frequency, cents and note coordinates in equal temperament |
| `resample.py` | `Resampler`, `pitch_ratio_transition`, `rational_ratio`, `resample` | Resampling by an arbitrary, possibly changing, ratio with linear interpolation |
| `reverb.py` | `AllpassFilter`, `CombFilter`, `SchroederReverb`, `comb_gain`, `reverberation_time` | Artificial reverberation: the comb and all-pass filters of Schroeder and the reverberator |
| `signal.py` | `Audio` | The value type for sound: samples, sample rate and start time |
| `spectral.py` | `spectral_centroid`, `spectral_flatness`, `spectral_flux`, `spectral_rolloff` | Spectral features of a signal, one value per STFT frame |
| `streams.py` | `AudioFileStream`, `AudioLiveStream` | Audio streams: from a WAV file and from a live input |
| `timescale.py` | `Harmonizer`, `pitch_shift`, `psola_time_stretch`, `time_stretch` | Time and pitch: a phase vocoder (time-stretch, pitch-shift), PSOLA and a harmonizer |
| `wav.py` | `read_wav`, `write_wav` | Reading and writing WAV files (RIFF) in PCM 16, 24, 32 bits and IEEE float 32 |
| `windows.py` | `blackman`, `get_window`, `hamming`, `hann`, `rectangular` | Window functions: rectangular, Hann, Hamming and Blackman |

### 2.34 graph

Path: `core/graph/`, beside the seven groups. The ontology: a typed graph with rules and actions, the graph as a spectrum, filters and wavelets, an execution DAG of estimators with a hash-chained provenance, anomaly and root-cause scores, and the estimation, recovery and learning of a graph from signals. Guide: [Ontology](docs/ontology/index.md).

| file | public names | what it is |
|---|---|---|
| `actions.py` | `Action`, `ActionRejected`, `apply_action` | Action: a STRIPS action with preconditions and effects |
| `adacgp.py` | `AdaCGP` | AdaCGP: online estimation of the graph shift operator from a time series |
| `anomaly.py` | `graph_anomaly_score`, `page_rank`, `random_walk_restart`, `root_cause_walk` | PageRank, random walk with restart, graph anomaly score |
| `causal.py` | `CausalGraph` | CausalGraph: a DAG with the DoWhy do-calculus |
| `change.py` | `structural_change` | Structural change between two graphs |
| `core.py` | `Graph` | Graph structure: weighted undirected graph, Laplacians |
| `dag.py` | `ExecutionDAG` | ExecutionDAG: a deterministic network of estimators |
| `dataflow.py` | `Dataflow` | Dataflow: describe where each signal comes from, then build the DAG |
| `filters.py` | `ChebyshevFilter`, `SpectralFilter`, `apply_filter`, `chebyshev_coefficients`, `chebyshev_filter`, `heat_kernel`, `low_pass` | Spectral filters on a graph (heat kernel, low-pass) and the |
| `fourier.py` | `GraphFourier`, `gft`, `igft` | Graph Fourier Transform |
| `gate.py` | `GateNode` | GateNode: an AnomalyGate as a node of an ExecutionDAG |
| `learning.py` | `learn_graph`, `weights_from_drops` | Informed graph learning: a graph from smooth signals and domain knowledge |
| `ontology.py` | `Constraint`, `ConstraintViolation`, `TypedGraph` | TypedGraph: a graph with node types, schema and constraints |
| `provenance.py` | `Provenance` | Provenance: a JSONL log of every run of a DAG node |
| `recovery.py` | `recover_graph_signal` | Recovery of a time-varying graph signal on a dynamic graph |
| `signal.py` | `GraphSignal` | GraphSignal: a :class:`Signal` whose values live on the graph nodes |
| `spectral.py` | `eigendecomposition`, `fiedler_vector`, `fix_sign` | Spectral decomposition of the graph Laplacian |
| `wavelet.py` | `SpectralWavelet`, `chebyshev_wavelet_terms` | Graph spectral wavelets from Chebyshev polynomials of even and odd order |

`ontology.py` and `dag.py` keep their graph in `_light.py` (a small directed multigraph, with the topological order of networkx) and need no graph package. `networkx` is needed by the PageRank scores, by `to_networkx()` and by `causal.py` (extra `graph`), `pygsp` only by the conversion in `core.py` (extra `graph`), and `dowhy` only by `CausalGraph` (extra `causal`).

### 2.35 finance

Path: `core/finance/`, beside the seven groups. The pre-trade checks, the hash-chained decision log, the Nasdaq ITCH feed and the FIX gateway. Guide: [Finance](docs/finance/index.md).

| file | public names | what it is |
|---|---|---|
| `audit_db.py` | `AuditDB` | The decision log of F6 in a PostgreSQL table, with the same hash chain |
| `config.py` | `ScheduleConfig`, `PreTradeConfig`, `RingConfig`, `PathsConfig`, `FinanceConfig`, `load_config` | Configuration of the finance blocks: one frozen dataclass per block |
| `decision_log.py` | `record_hash`, `DecisionLog` | A decision log with a SHA-256 hash chain, one JSON line per record |
| `demo.py` | `main` | Demo command: synthetic feed, checker, log, one JSON line on stdout |
| `feed.py` | `frame`, `iter_itch` | Read a file of framed Nasdaq ITCH 5.0 order messages |
| `fix_gateway.py` | `send_orders` | A FIX 4.4 initiator that sends limit orders and collects the reports |
| `itch.py` | `decode_message` | Decode one Nasdaq TotalView-ITCH 5.0 order message |
| `pretrade.py` | `Decision`, `PreTradeChecker` | Pre-trade limits for one order, from SEC Rule 15c3-5 (c)(1) |
| `ring.py` | `RingBuffer` | A ring buffer with preallocated storage for one producer and one consumer |
| `schedule.py` | `twap_schedule`, `vwap_schedule` | Schedules that split a parent order into slices over time |
| `status.py` | `collect_status`, `main` | Status command: one JSON object with the configuration state |
| `synthetic.py` | `synthetic_itch` | Synthetic Nasdaq ITCH 5.0 order messages, deterministic from SHA-256 |

## 3. dynamics

| file | public names | what it is |
|---|---|---|
| `passivity_cbf_controller.py` | `manipulability`, `solve_control_qp` | passivity controller and QP solver |
| `six_dof_pbc_cbf_controller.py` | `manipulability`, `rotation_error`, `solve_control_qp` | six-DOF passivity controller |
| `urdf_dynamics.py` | `RigidBodyModel` | rigid-body model from URDF |

## 4. checks

| file | public names | what it is |
|---|---|---|
| `check_estimator.py` | `check_repr`, `check_repr_clone_equal`, `check_clone`, `check_clone_new_params`, `check_clone_independent`, `check_get_params_signature`, `check_default_params_non_mutable`, `check_mutate_idempotent`, `check_pickle_roundtrip`, `check_docstring`, `check_describe_serializable`, `check_state_dict_roundtrip`, `check_learn_one_does_not_modify_x`, `check_clone_drops_learned_state`, `check_predict_before_learning`, `check_classifier_proba_sum`, `check_classifier_multiclass_bool`, `check_dt_accepted`, `check_non_increasing_t_does_not_raise`, `check_estimator`, `check_roc_auc` | API and behaviour checks for estimators |
| `robot.py` | `check_step_is_pure`, `check_step_is_jittable`, `check_p99_within_budget`, `check_memory_growth_bounded`, `check_estimate_variance_non_negative`, `check_schema_json`, `check_health_is_reachable`, `check_checkpoint_roundtrip` | robot-oriented checks |

### 4.1 How `check_estimator` runs

`check_estimator(est, allow_not_applicable=None)` runs the checks of both files in a fixed order on one estimator, which learns along the way: construction and cloning (`repr`, `clone`, `get_params_signature`, `default_params_non_mutable`, `mutate_idempotent`), serialisation (`pickle_roundtrip`, `describe_serializable`, `state_dict_roundtrip`), learning (`learn_one_does_not_modify_x`, `clone_drops_learned_state`, `predict_before_learning`), the role checks (`classifier_proba_sum`, `classifier_multiclass_bool`, `roc_auc`), time (`dt_accepted`, `non_increasing_t_does_not_raise`) and the robot checks (`step_is_pure`, `step_is_jittable`, `p99_within_budget`, `memory_growth_bounded`, `estimate_variance_non_negative`, `schema_json`, `health_is_reachable`, `checkpoint_roundtrip`).

Each check ends in one of four ways:

| result | what `check_estimator` does |
|---|---|
| the check passes | the name goes to `run` |
| `AssertionError`, or any other exception | the check fails; the call raises `AssertionError` with every failure |
| `NotImplementedError` or `AttributeError` | not applicable; the call raises `AssertionError` unless the check is in `allow_not_applicable` |
| the name is in `est._unit_test_skips()` | the check does not run; the name goes to `skipped` |

A skip name matches with or without the `check_` prefix. The call returns `{"run", "not_applicable", "skipped", "failed"}`.

### 4.2 Declared skips

`Root._unit_test_skips()` returns an empty set. The estimators that override it with a non-empty set are:

| estimator | skipped | reason | test that proves the skip |
|---|---|---|---|
| `ChauvenetScorer` | `check_roc_auc` | the score is inverted (ROC-AUC 0.0) | `test_chauvenet_skip_is_honored` in `test/core/online/anomaly/test_streaming_filters.py` |
| `PayloadEstimator` | `check_clone`, `check_repr_clone_equal`, `check_clone_drops_learned_state` | the model is a robot and cannot be cloned | `test_clone_skip_is_honoured_for_payload`, `test_repr_clone_equal_skip_is_honoured_for_payload` and `test_clone_drops_learned_state_skip_is_honoured_for_payload` in `test/core/online/linear/test_estimator_checks.py` |

A new skip needs a test of the same kind: it shows that the skip is declared, that `check_estimator` leaves the check out, and, where it can, that the check would fail on that estimator.

### 4.3 Two checks worth knowing

`check_clone_drops_learned_state` builds a fresh instance from `get_params(deep=False)`; a constructor that does not accept its own parameters makes the check not applicable. It runs on an estimator that has already learned, clones it, and requires every attribute of the clone with a trailing underscore to equal the value the constructor gives. Numbers and arrays, `nan` included, are compared with `_same` (values and shape); `None`, strings and dicts with `==`.

`check_step_is_pure` calls `step(state, v)` twice from the same state and compares every leaf of the new state and of the output with `_same`, so scalars, vectors and matrices (Kalman filters, `OnlineAR`) are covered.

## 5. bridges

| file | public names | what it is |
|---|---|---|
| `llm.py` | `LLMEmbeddingClassifier` | classifier over LLM embeddings |
| `river.py` | `to_river`, `from_river` | bridge to existing online-learning libraries |
| `sklearn.py` | `SklearnClassifier`, `SklearnRegressor`, `SklearnTransformer`, `from_sklearn` | a Dense-Armor online estimator wrapped as a scikit-learn estimator |
| `tensorflow.py` | `to_jax`, `to_tf`, `KerasLayer`, `KerasAdapter`, `from_keras` | tensors and Keras layers to and from JAX (needs TensorFlow) |
| `torch.py` | `to_jax`, `to_torch`, `TorchModule`, `TorchAdapter`, `from_torch` | tensors and `torch.nn` modules to and from JAX (needs PyTorch) |

## 6. utility/ and armor.py

| file | public names | what it is |
|---|---|---|
| `armor.py` | `Armor`, `main` | public class and entry point |
| `damping_operator.py` | `apply_damping_blend` | damping blend operator |
| `engine.py` | `dynamic_damping_gain`, `AdaptiveSignalStabilizer` | adaptive signal stabilizer |
| `hybrid_engine.py` | `hybrid_filter` | hybrid arming engine |
| `memory.py` | `MemoryPressureError`, `UniversalMemoryGuard` | memory guard |
| `noise.py` | `AIHardwareProfiler` | hardware profiler |
| `preset.py` | | presets |

Package-level files: `_compat.py` keeps the old import paths working (each old name resolves to the same module object).

## 7. mcp_server

| file | public names | what it is |
|---|---|---|
| `models.py` | `CleanSignalInput`, `DetectAnomaliesInput`, `RobustFilterInput`, `HealSeriesInput`, `StreamStartInput`, `StreamUpdateInput`, `StreamEndInput` | input models for the MCP tools |
| `server.py` | `main` | MCP server entry point |
| `tools.py` | `catch_errors`, `dense_armor_health`, `dense_armor_clean_signal`, `dense_armor_detect_anomalies`, `dense_armor_robust_filter`, `dense_armor_heal_series`, `dense_armor_stream_start`, `dense_armor_stream_update`, `dense_armor_stream_end` | MCP tools |

## 8. ml

One module per family. A class subclasses `MLBase` (which includes `SklearnCompat`) (`base.py`, itself a `roles.Root`): `fit(X, y=None)` takes the whole table and returns `self`, and the results are attributes with a trailing underscore. Each module lists in `STOPPED` the online classes of the family whose reference defines the algorithm only on a stream.

| file | public names | what it is |
|---|---|---|
| `_sklearn_compat.py` | `SklearnCompat`, `estimator_kind` | Mixin of `MLBase`: `__sklearn_tags__`, `score` and `fit_transform`, so that a class passes where scikit-learn expects an estimator |
| `anomaly.py` | `ChauvenetScorer`, `HampelFilter`, `LocalOutlierFactor`, `SigmaClipScorer`, `TukeyScorer` | Anomaly detection on a whole series or a whole table |
| `base.py` | `MLBase`, `finite`, `finite_pairs` | Base class of the machine learning algorithms of Dense-Armor |
| `bayes.py` | `MultinomialNB`, `BernoulliNB`, `CategoricalNB`, `ComplementNB` | Naive Bayes classifiers fitted on the whole table by counting |
| `drift.py` | `CUSUMDriftDetector` | Change detection on a whole series |
| `ensemble.py` | `BaggingClassifier`, `BoostingClassifier`, `ExponentiallyWeightedAverage`, `VotingClassifier`, `StackingClassifier` | Ensembles fitted on the whole table |
| `forest.py` | `RandomForestClassifier`, `ExtraTreesRegressor` | Forests of trees grown on bootstrap samples or with random thresholds |
| `linear.py` | `LinearRegression`, `LogisticRegression`, `BayesianLinearRegression` | Linear models fitted on the whole table |
| `multiclass.py` | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier` | Multiclass strategies built on a binary classifier fitted on the whole table |
| `multioutput.py` | `PerOutputClassifier`, `PerOutputRegressor`, `ClassifierChain`, `RegressorChain`, `ProbabilisticClassifierChain` | Models with several targets, built on a single-target model fitted on the whole table |
| `neighbors.py` | `KNNClassifier`, `KNNRegressor` | k-nearest-neighbour models on the whole training table |
| `optim.py` | | the five optimisers have no form on the whole table: they are listed in `STOPPED` |
| `preprocessing.py` | `StandardScaler`, `EWScaler`, `RobustScaler`, `MinMaxScaler`, `VarianceThreshold`, `SelectKBest`, `JointDerivatives`, `JointPower`, `Tokenizer`, `BagOfWords`, `TFIDF`, `FeatureHasher`, `TextVectorizer` | Preprocessing |
| `proba.py` | `Beta`, `Gaussian`, `Multinomial` | Distributions fitted on the whole sample |
| `rules.py` | | `AMRulesRegressor` is listed in `STOPPED` |
| `stats.py` | `Covariance`, `Correlation`, `RollingCovariance`, `RollingCorrelation`, `Autocorrelation`, `Moments`, `ColumnMoments`, `EWStats`, `RollingMedian`, `ShrinkageCovariance` | Statistics computed on the whole table |
| `tree.py` | `BatchDecisionTreeClassifier`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `MondrianForestClassifier`, `MondrianForestRegressor` | Decision trees and Mondrian forests grown on the whole table |
| `vision.py` | `DenseFlow`, `GlobalMotion`, `MotionMask`, `PCA`, `RandomProjection` | optical flow between two frames, global shift, motion mask, random projection and PCA |

## How data flows

A sample enters as a `Signal` from a reader in `core/signals/stream` (`iter_csv`, `iter_rosbag`,
`iter_array`, `merge_by_time`, `shuffle`). It passes through transformers from `core/infrastructure/compose`
(`Select`, `Discard`, `FuncTransformer`) and `core/signals/preprocessing` (scalers, joint
derivatives, text). The transformed sample reaches an estimator built on `roles/` — a classifier,
regressor or anomaly detector from `core/online/learn`, `core/online/tree`, `core/online/forest`,
`core/online/bayes`, `core/online/linear`, `core/online/neighbors`, `core/online/rules`, `core/online/timeseries`,
`core/online/ensemble`,
`core/online/cluster`. Its
predictions are scored by a metric from `core/evaluation/metrics` (`Accuracy`, `RollingAUC`,
`EventMetrics`) driven by `core/evaluation/evaluate` (`progressive_val_score`, `evaluate_events`). A
model can be wrapped in `roles/Protected`, with a detector from `core/online/anomaly` or
`core/online/drift`, to skip learning on flagged samples.

A table that is already complete is read at once by the classes of `ml/` with `fit`. A network of `core/deep/neural` is built from layers, joined in a `Sequential`, trained by a `Trainer` on mini-batches, and placed in a pipeline of `roles/` through `AsTransformer`.

## Outside the package

`tools/dashboard/` is the web application (the dashboard of the finance system: `app.py`, `chain.py`, `sections.py`, `templates/` and `static/`), in the second tree `tools/` as the dashboard of Dense-Evolution is. It is not a part of `dense_armor`: `pyproject.toml` lists only `dense_armor*` and `pipelines*` as packages, so the wheel on PyPI does not contain it. It imports the finance primitives of `core/finance/` and is not imported by them. It is imported as `dashboard` with `tools` on the path and runs with `python -m dashboard.app --config <file.toml>`.

Compiled core. `setup.py` compiles `_adwin_core.py` and `_hst_core.py` only with `DENSE_ARMOR_CYTHON=1`; without it the package is pure Python and the classes use their Python code. The workflow `.github/workflows/wheels.yml` builds the compiled wheels (checked by `tools/wheel_check.py`), the pure wheel and the sdist; a tag `testpypi-<version>` uploads them to TestPyPI and a tag `v<version>` to PyPI. `benchmarks/compiled_core.py` measures the cost with the install in use.

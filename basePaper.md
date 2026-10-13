# Extracted PDF Content

Source: Adaptive_Fuzzing_Framework_for_Embedded_Systems_Vulnerability_Detection_Using_Reinforcement_and_Deep_Learning.pdf

Text extracted from the PDF. Figures and mathematical notation may not be fully preserved.


---

## Page 1

(name)
Adaptive Fuzzing Framework for Embedded
Systems Vulnerability Detection Using
Reinforcement and Deep Learning
Hafiz Muhammad Soban Khan, Kostas Pashiourtides, Angelos K. Marnerides
Dept. of Electrical and Computer Engineering, KIOS Research and Innovation Center of Excellence,
University of Cyprus, Nicosia, Cyprus
{khan.hafiz-muhammad-soban, pashiourtides.costas, marnerides.angelos}@ucy.ac.cy
Abstract—Embedded systems serve as the backbone of geneous architectures. These constraints significantly hinder
critical national infrastructures (CNI), controlling industrial the application of traditional security analysis tools [4].
automation, transportation networks, medical devices, and
Furthermore, embedded systems deployed in interconnected
energysystems.Despitetheircentralrole,thesesystemsremain
environments such as the Internet of Things (IoT) and
vulnerableduetoconstrainedhardware,proprietaryfirmware,
and limited support for scalable security analysis. While tech- Cyber-Physical Systems (CPS) are especially susceptible to
niquessuchasstaticanalysis,symbolicexecution,andmanual remote exploitation. Attackers can target exposed peripher-
code review have been applied to embedded vulnerability als and protocol interfaces to perform privilege escalation,
detection, they often fail to uncover zero-day bugs or adapt
inject faults, or bypass authentication mechanisms. Despite
to complex, state-dependent execution patterns. Fuzz testing,
the prevalence of static analysis, symbolic execution, and
which systematically generates and executes large volumes of
test inputs, has emerged as a promising dynamic analysis manualcodeaudits,zero-dayvulnerabilitiesremaindifficult
methodforthisdomain.Inthiswork,weproposeanAdaptive to uncover due to scalability issues and lack of runtime
Fuzzing Framework that integrates Reinforcement Learning adaptability [5].
(RL) and Deep Learning (DL) with the AFL++ fuzzing engine
Fuzz testing (fuzzing) has emerged as an efficient, auto-
to intelligently guide mutation scheduling and seed selection.
mated technique for discovering security flaws through the
Our design introduces a PPO-based mutation scheduler and a
DL-based seed optimizer that leverage execution feedback to injection of systematically mutated inputs [6]. In particular,
prioritize high-impact inputs and dynamically adapt mutation feedback-guidedfuzzerssuchasAFL++[7]andAngora[6]
strategies. Additionally, we incorporate lightweight QEMU- haveachievedconsiderablesuccessinexposinghiddenbugs
based hardware emulation to enable scalable fuzzing of em-
in general-purpose software. However, traditional fuzzers
beddedtargetswithoutfull-systemvirtualization.Throughour
often rely on random or heuristic-based mutation strategies
evaluation on the LAVA-M benchmark and Zephyr RTOS
components (UART and Modbus), we demonstrate that our that are ill-suited for the complex I/O behavior and state-
frameworkimprovescodecoveragebyover20%,reducestime- dependentexecutionlogicofembeddedfirmware.Moreover,
to-exploitby34%,anduncoversmemorycorruptionandlogic such tools struggle with incomplete code coverage, lack of
bugsinresource-constrainedenvironments.Theseresultshigh-
standardized debugging support, and the limited observabil-
light the effectiveness of AI-enhanced fuzzing for automated,
ityinherenttoembeddedplatforms[5],[8].Thesechallenges scalable vulnerability detection in embedded systems.
have motivated the development of more intelligent and
adaptable fuzzing techniques tailored to embedded targets.
I. INTRODUCTION To address these limitations, recent research has focused
As embedded computing proliferates across modern so- onintegratingArtificialIntelligence(AI)techniquesparticu-
ciety from autonomous vehicles and industrial automation larlyReinforcementLearning(RL)andDeepLearning(DL)
to medical devices and consumer electronics ensuring their into fuzzing pipelines [9]. These AI-driven approaches can
security has become a critical concern [1], [2]. These sys- learn optimal mutation and seed scheduling strategies from
tems,oftenembeddedwithinCriticalNationalInfrastructure execution feedback, enabling adaptive input generation and
(CNI), are responsible for safety critical functions such as prioritization of test cases with higher vulnerability expo-
real-time monitoring, control, and feedback. Their compro- sure potential. Among these, Proximal Policy Optimization
misecanleadtocascadingfailures,includingdatabreaches, (PPO), a widely adopted RL algorithm, has shown promise
operational disruptions, or physical damage [3]. in balancing exploration and exploitation for effective path
Compared to general purpose computing platforms, em- discovery [10].
bedded systems operate under stringent constraints, includ- Inthiswork,weproposeanadaptiveandscalablefuzzing
inglimitedmemory,processingcapacity,andrealtimedead- frameworkdesignedspecificallyforembeddedsystemsecu-
lines, while often executing proprietary firmware on hetero- rity testing. Our solution enhances AFL++ by embedding a
979-8-3315-1538-6/25/$31.00 ©2025 IEEE
56806211.5202.65356CSD/9011.01
:IOD
|
EEEI
5202©
00.13$/52/6-8351-5133-8-979
|
)CSD(
gnitupmoC
eruceS
dna
elbadnepeD
no
ecnerefnoC
EEEI
5202
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 2

PPO-basedRLagentforintelligentmutationschedulingand extends binary instrumentation support to programmable
a DL-guided test case optimizer for seed prioritization. The logiccontrollers(PLCs)forembeddedcontrollogicanalysis.
architectureemployslightweightQEMU-basedemulationto However,thesetoolsprimarilyrelyonstaticheuristicsand
support scalable testing of embedded targets without the offer limited adaptability to real time execution feedback or
need for full-system hardware deployment. This enables evolving input output behaviors.
effective fuzzing under constrained environments while pre- TABLE I: Taxonomy of Related Work. Key: • = Full
serving feedback fidelity. Support, ▶ = Limited Support, ◦ = No Support. Columns
Ourframeworkrepresentsasteptowardintelligent,adap-
are organized by core features relevant to adaptive fuzzing
tive, and hardware-agnostic vulnerability detection in em-
in embedded systems.
bedded systems. It automates fuzzing configuration and test
generation through execution-aware learning mechanisms,
reducing reliance on manual tuning and platform-specific
heuristics.
Approach
Contributions:Thekeycontributionsofthispaperareas
follows:
• Wedesignareinforcementlearningaugmentedfuzzing
frameworkthatintegratesPPObasedmutationschedul-
ing to maximize code coverage and crash discovery,
along with a deep learning based seed optimizer that
ranks and prioritizes inputs based on historical execu-
tion traces. This allows the fuzzer to focus mutations
on high impact seeds using feedback-aware utility es-
timation [4], [11].
• We build a modular and scalable architecture combin-
ingAFL++,QEMUbasedhardwareemulation,andAI-
driven feedback loops. This design enables platform
independent,realtimefuzzingacrossdiverseembedded
environments without the need for full system virtual-
ization.
• We conduct comprehensive evaluations on both syn-
thetic (LAVA-M) and real world (Zephyr RTOS) tar-
gets, validating the framework’s generalizability and
outperforming state of the art fuzzers in terms of code
coverage, bug discovery, and time to exploit.
II. RELATEDWORK
In this section, we provide a structured overview of
existingfuzzingtechniques,focusingonembeddedsystems,
AI-enhanced fuzzers, and scalability across embedded ar-
chitectures. Table I summarizes key differences between
our framework and related work across core features such
as embedded compatibility, AI integration, and mutation
strategy diversity.
A. Fuzzing for Embedded Firmware
Embedded firmware poses significant challenges for au-
tomated security analysis due to its proprietary execution
logic, real-time constraints, and tight coupling with hard-
ware.TraditionalfuzzerssuchasAFL++[7],LibFuzzer,and
Peachrequireextensiveadaptationtobeusableonembedded
targets. Recent works like Fuzzware [5] and HALucina-
tor [12] mitigate this by modeling memory-mapped I/O and
emulatingHALfunctionsthroughQEMUandAvatar2[13],
thus enabling high-fidelity firmware rehosting. ICSFuzz [8]
troppuSdeddebmE noitargetnILD/LR elbitapmoCSOTR
desab-UMEQ
dediuG-egarevoC gniludehcSdeeS ygetartSnoitatuM
▶ ◦ ◦ ▶ • ◦ ▶ AFL++[7]
◦ ▶ ◦ ◦ • ◦ ▶ NEUZZ[6]
◦ ◦ ◦ ◦ • ◦ •
Angora[14] ▶ ◦ ◦ ◦ • ▶ ▶
MOPT[15]
• ◦ • • ▶ ◦ ▶
Fuzzware[5]
• ◦ • ◦ ▶ ◦ ◦ ICSFuzz[8]
▶ • ◦ ◦ • • ▶
AFL-RL[10]
• • • • • • •
Ours (Adaptive)
B. AI-Enhanced Fuzzing Techniques
The integration of AI in fuzzing has introduced adaptive
capabilities in input generation and path exploration. Deep
learning-based approaches such as NeuFuzz [9] and Deep-
Fuzz [11] prioritize paths with high vulnerability potential
using predictive models. NeuFuzz guides mutation through
path prediction, while DeepFuzz generates structured C
programs via sequence-to-sequence modeling.
Generative Adversarial Networks (GANs) have also been
explored to synthesize valid protocol-compliant inputs.
GANFUZZ [5] and RapidFuzz [11] use GANs to produce
inputs informed by protocol grammars and learned seed
distributions. While effective at generating structured test
cases, these methods are typically static and lack real-time
adaptation.
In contrast, reinforcement learning (RL)-based fuzzing
techniques have demonstrated the ability to evolve
fuzzing strategies through feedback. For example, BertRL-
Fuzzer [16] combines BERT embeddings with RL to drive
fuzzinginwebapplications,whileNEUZZ[6]appliesneural
programsmoothingtoenablegradient-basedmutation.How-
ever, most of these systems are not optimized for embedded
targetsandoftenlackruntimeadaptivity.Ourworkbuildson
this line of research by introducing a PPO-based RL agent
that dynamically learns mutation strategies and couples it
withadeepQ-learningmodelforseedrankingbothtailored
for embedded firmware contexts.
C. Reinforcement Learning and AFL++ Integration
Reinforcement learning offers a powerful mechanism
for adaptive fuzzing through the formulation of mutation
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 3

schedulingasaMarkovDecisionProcess(MDP).Toolslike
MOPT [15] apply particle swarm optimization (PSO) for
mutation selection, but rely on fixed heuristics and exhibit
limited exploration capability.
We open-sourced our Adaptive Fuzzing framework to
promote reproducibility and future research. In contrast, our
approach integrates a PPO-based RL agent with AFL++’s
core engine, enabling feedback-aware mutation scheduling.
As illustrated in Section III, we use coverage and crash
feedback to train an agent that selects effective mutation Fig. 1: Overview of the adaptive fuzzing framework, show-
strategies over time. Additionally, a DL-guided seed opti- ing interactions among AFL++, the RL agent, the DL seed
mizer enhances prioritization within AFL++’s input queue, optimizer, and the external mutator module.
making our system more intelligent and responsive than
prior AFL++ variants. a controlled yet realistic environment. This eliminates the
need for full system deployment while preserving accu-
D. Scalability and Embedded Platform Diversity rate memory behavior and interrupt logic. Combined with
AFL++’s persistent mode and forkserver mechanisms, our
A persistent challenge in embedded fuzzing is cross-
setup allows high throughput, scalable fuzzing of embedded
platform portability. Tools such as P2IM [4], Avatar2 [7]
programs, as QEMU supports a wide range of architectures
support firmware re-hosting but require complex, platform-
and enables parallel fuzzing of embedded targets without
specific configuration. These frameworks also do not incor-
requiring physical hardware or full-system deployment.
porate learning-based mutation adaptation or seed schedul-
ing.
Our framework adopts a modular design that leverages B. Architecture Overview
QEMU based emulation and architecture specific feedback Figure 1 illustrates the proposed framework compris-
to support ARM, RISC-V, and x86 targets. Unlike previ- ing three core components: the AFL++ Core Engine, the
ous work, it combines AI-driven scheduling and mutation RL based Mutation Scheduler, and the DL based Seed
refinement within a unified, architecture agnostic AFL++ Optimizer. AFL++ executes test cases and gathers edge
extension facilitating scalable and intelligent fuzzing across coverage and crash feedback. This feedback is routed to the
heterogeneous embedded platforms. RL agent, which selects mutation strategies via Proximal
Policy Optimization (PPO), and to the DL module, which
III. METHODOLOGY prioritizesseedsusingarecurrentneuralnetworktrainedon
historical execution traces.
This section presents the design and implementation
A feedback aggregator consolidates run-time signals cov-
of our Adaptive Fuzzing Framework. The system extends
erage data, execution traces, and fault metadata into a
AFL++ with reinforcement learning (RL) and deep learning
structured format for both learning modules. This abstrac-
(DL) components to improve fuzzing efficiency through
tion separates instrumentation from learning logic, ensur-
intelligent mutation scheduling and seed prioritization. It is
ing consistent updates across fuzzing targets. An integra-
designed to operate with minimal hardware dependencies
tion interface, implemented over UNIX sockets, coordinates
and adapt dynamically to execution feedback. We first
communication between AFL++, the learning agents, and
describetheoverallarchitecture,followedbytheRLandDL
the external mutator, enabling real time synchronization of
learning components, and conclude with the experimental
mutation scheduling and seed selection.
setup used for evaluation.
The architecture is explicitly designed for scalability. Its
modular structure decouples the RL and DL components
A. AFL++ and QEMU Integration
from the fuzzing engine, allowing asynchronous operation
We begin by outlining the foundations upon which our andindependentdeploymentacrossCPUcoresordistributed
framework is built. AFL++ is a widely adopted coverage- systems. QEMU based user mode emulation abstracts hard-
guided fuzzer with an extensible architecture that al- ware specific dependencies, supporting concurrent fuzzing
lows integration with custom mutators and instrumentation of diverse architectures (e.g., ARM, RISC-V, x86) without
tools[7].Inoursetup,AFL++servesasthecorefuzzingen- full system virtualization. These properties enable efficient,
gine, responsible for test case execution, coverage feedback high throughput fuzzing compatible with CI pipelines and
collection, and forkserver-based mutation loops. adaptable to heterogeneous embedded environments.
To support embedded targets, we utilize QEMU-based 1) RL-Based Mutation Scheduling: To guide mutation
virtualization.QEMUemulatesARMCortex-M3andRISC- decisions adaptively, we formulate mutation scheduling as a
V targets in user-mode, enabling firmware execution in Markov Decision Process (MDP). Our reinforcement learn-
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 4

ing agent uses Proximal Policy Optimization (PPO) [17] to
learn an optimal mutation strategy policy π (a|s) that maps
θ
fuzzing states to mutation actions.
Each state s ∈ S encodes a 128-dimensional binary
vector representing code coverage, combined with a 64-
dimensional mutation history vector. The action a ∈ A
selects a mutation strategy from the AFL++ operator pool.
The reward function is designed to reinforce behaviors
that increase code coverage, trigger crashes, or explore
semantically novel paths:
Fig. 2: Architecture of the deep learning-based seed priori-
tization module. Execution traces are encoded by an RNN
R =∆ +λ ·I +λ ·I , (1)
t coverage crash crash novelty novel and passed to a DQN for reward estimation. Ranked seeds
where I represents indicator functions, and λ are tunable guide adaptive scheduling via Q-learning.
weight parameters.
Policy updates use PPO’s clipped surrogate objective: The resulting test case is executed, and the coverage/crash
feedback is looped back into both learning agents.
L(θ)=E t [min(r t (θ)A t ,clip(r t (θ),1−ϵ,1+ϵ)A t )], This real-time integration ensures compatibility with
(2) AFL++’s persistent execution mode and QEMU-based tar-
with r t (θ) as the probability ratio of new to old policy and gets, while extending its mutation engine with reward-
A t the advantage estimate. guided, intelligent logic.
Algorithm 1 outlines the adaptive fuzzing loop. The RL
scheduler retrains every N iterations using feedback from C. Evaluation Setup
AFL++, reinforcing strategies that result in higher utility. 1) Target Environments: We selected LAVA-M and
This allows the agent to progressively improve mutation Zephyr RTOS to evaluate both synthetic and real world
effectiveness with minimal manual tuning. embedded environments. LAVA-M utilities (e.g., base64,
2) DL-BasedSeedPrioritization: Figure2depictsthear- md5sum)offerreproduciblegroundtruthbugs,whileZephyr
chitecture of the DL-based seed prioritization module. Each components (UART and Modbus) are representative of
fuzzing input is represented as an execution trace, encoded industrial protocols and peripheral drivers in constrained
using a Recurrent Neural Network (RNN) that captures embedded systems:
temporal dependencies in coverage and fault feedback. The • LAVA-M Benchmark Suite: A synthetic dataset that
encodedlatentvectorispassedtoaDeepQ-Network(DQN) injectsmemorycorruptionbugsintoUnixutilitiessuch
that estimates the expected long-term reward for mutating asbase64,uniq,who,andmd5sum.Itoffersrepro-
that seed. ducible ground truth for bug discovery and coverage
The Q-learning update rule is: evaluation [6].
(cid:104) (cid:105) • Zephyr RTOS: A preemptive, modular real-time op-
Q(s,a)←Q(s,a)+α r+γmaxQ(s′,a′)−Q(s,a) ,
erating system widely adopted in IoT and embedded
a′
(3) applications. We targeted two key components UART
where α = 0.001 is the learning rate, γ = 0.95 is the asynchronous receive and Modbus RTU stack which
discountfactor,andr istherewardobtainedfromexecuting were isolated and compiled as standalone C programs.
the seed. These were emulated using QEMU with ARM Cortex-
The DQN ranks seeds in AFL++’s queue based on their M3 and RISC-V support [12], [5], [8].
predicted utility. This ranking is used to prioritize high- In Zephyr, interrupt-driven operations were approximated
impactseedsformutation.Unlikestaticheuristics,thisdeep usingFIFO-basedISRsimulation,andtimer-basedlogicwas
learning-based scheduler adapts over time and improves replaced with polling to enable deterministic fuzzing. This
input selection in resource-constrained environments. hybridsetupallowedemulationofembeddedbehaviorwhile
3) Integration with AFL++: To enable seamless coordi- supporting reproducible and feedback-driven analysis.
nation between AFL++, the RL scheduler, and the DL seed 2) Targeted Fuzzing Components: We selected UART
optimizer, we implemented a high-performance external and Modbus RTU due to their relevance in industrial and
mutator interface in C/C++, using UNIX domain sockets embedded applications. These modules are known to be
for communication. vulnerabletosubtlememorycorruptionandprotocolparsing
Ateach fuzzingiteration,AFL++ selectsaseed, whichis flaws.
ranked and potentially refined by the DL optimizer. The RL a) UART Driver.: We transformed the
agent then selects a mutation strategy based on the current uart_async_rx.c module into a standalone fuzzing
state, and the mutator applies it to the prioritized seed. target with the following modifications:
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 5

Algorithm 1 Adaptive Fuzzing with AFL++ 64 GB RAM, and Ubuntu 22.04. QEMU v7.2 was used
Require: Initial seed inputs I , AFL++ trace T, PPO RL Agent, for ARM/RISC-V emulation. AFL++ v4.08c with Clang 14
0
DL Optimizer enabled persistent instrumentation and feedback tracking.
Ensure: Mutated inputs I′, coverage data, crash logs CrashesweretriagedusingGDBandcustomstack-checking
1: Initialize AFL++, RL Agent (π θ ), DL Optimizer, External scripts.
Mutator
2: while fuzzing is active do
3: Select seed I from AFL++ queue IV. EVALUATION
4: Refine I via DL Optimizer using historical trace T
This section evaluates the performance of the proposed
5: Execute I on target and collect feedback F
6: if F has new coverage/crash then AdaptiveFuzzingFrameworkacrossbothsyntheticandreal-
7: Store I in corpus and dataset D worldembeddedenvironments.Experimentswereconducted
8: end if on the LAVA-M benchmark suite and Zephyr Real-Time
9: if iteration mod N == 0 then
Operating System (RTOS). Evaluation is performed using
10: Update RL policy π θ using PPO on D the following five key metrics:
11: end if
12: Compute UCB values for all mutation strategies • CodeCoverage:Percentageofuniquebasicblocksand
13: Mutate seed I′ ←Mutator(I,argmax i UCB i ) edges exercised, reflecting path exploration depth.
14: if I′ yields novel behavior then
15: Enqueue I′ in AFL++ • Mutation Efficiency: Proportion of generated inputs
that lead to new coverage, indicating fuzzing quality.
16: end if
17: if iteration mod M == 0 then • Vulnerability Detection: Number of ground truth or
18: Update DL Optimizer on D confirmed bugs triggered during execution.
19: end if • Time-to-Exploit (TTE): Time taken to discover the
20: end while
first vulnerability after campaign initiation.
21: return crashes, coverage stats, and mutated inputs
• Throughput:Numberoftestcasesexecutedpersecond
under QEMU-based emulation.
• ISR abstraction via FIFO simulation to emulate asyn-
Each metric captures a distinct aspect of fuzzing perfor-
chronous data input.
mance: coverage indicates path exploration, mutation effi-
• Replacement of DMA interactions with static memory
ciency reflects input quality, vulnerability detection assesses
pools.
security impact, TTE measures exploit discovery latency,
• Redirection of error logging macros (LOG_ERR) to
and throughput gauges fuzzing scalability.
printf() for triage.
b) ModbusRTUProtocol.: Themodbus_rtu.chan-
dler was isolated and refactored as follows: A. Benchmark I: LAVA-M Evaluation
• CRCchecksremovedtoallowmalformedinputtesting. LAVA-M[6]isasyntheticbenchmarkthatinjectsmemory
• Timers replaced with polling-based state transitions. corruption vulnerabilities into four Unix utilities base64,
• Input frame size capped at 256 bytes to reflect con- md5sum,uniq,andwho.Thesetargetsvaryincomplexity
strained deployments. and control flow behavior. For example, who is considered
These adjustments yielded self-contained, deterministic a complex target due to its state-dependent parsing logic
fuzzing targets amenable to AFL++ instrumentation and and file backed I/O routines, which delay fault activation
feedback collection. and require deep execution paths to trigger embedded bugs.
3) Fuzzing Harness Design: Custom harnesses were im- These utilities were chosen due to their varying structural
plemented for both modules. Each harness accepts input complexity. base64 evaluates basic parsing robustness,
through standard file descriptors and enforces consistency md5sum tests hash processing paths, uniq exposes string
invariants. deduplication and memory patterns, while who introduces
The UART harness simulates peripheral input via FIFO file-backed state dependent parsing ideal for evaluating
injection, while the Modbus harness focuses on parsing adaptive fuzzing under real world input complexity.
logic without early termination. Both include assertions a) Vulnerability Detection Accuracy: Table II presents
for memory safety violations and abnormal control flow, thenumberofgroundtruthbugsdetectedbyvariousfuzzers.
enabling precise crash detection. Our Adaptive Fuzzer outperforms all baselines, particularly
4) Execution Flow Integration: Algorithm 1 summa- onwho,wherethelearning-basedschedulingovercomesthe
rizes the adaptive fuzzing loop. Each iteration consists of inputstructuredependenciesanddeeperexecutionpathsthat
seed selection, DL-guided refinement, RL-driven mutation hinder traditional heuristics.
scheduling,executionviaAFL++,andfeedbackupdate.The b) Code Coverage and Mutation Efficiency: Figure 3
agents retrain periodically based on accumulated results, shows aggregate code coverage across all four LAVA-M
ensuring dynamic adjustment to the fuzzing context. targets. Our framework consistently achieves broader cov-
5) Experimental Infrastructure: Experiments were con- erage than all baselines. This is enabled by the PPO-driven
ducted on a Linux machine with Intel i7-12700K CPU, mutation scheduler that adaptively learns which strategies
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 6

TABLEII:VulnerabilitiesDetectedbyFuzzersonLAVA-M
efficiencyarekeyindicatorsofafuzzer’sresponsivenessand
Benchmarks
inputquality.AssummarizedinTableIV,ourframeworkre-
ducesTTEonLAVA-Mby34.4percentandboostsmutation
Fuzzer base64 md5sum uniq who
efficiencyby47.6percentcomparedtoAFL++,highlighting
AFL 0 0 2 1
AFL++ 3 1 19 772 its ability to rapidly discover critical vulnerabilities using
MOPT 2 3 N/A N/A fewer, more effective inputs.
Angora 48 57 26 27
NEUZZ 46 55 27 1562
Ours(Adaptive) 50 58 29 1611
B. Benchmark II: Zephyr RTOS Evaluation
yield deeper paths, and the DL-based seed prioritizer that
Toassessrealworldapplicability,wetargetedtwoZephyr
amplifies inputs with high future reward signals.
RTOS components UART and Modbus RTU using AFL++
with persistent mode and QEMU based emulation. These
modules represent typical low level drivers and protocol
handlers found in industrial systems.
OurAdaptiveFuzzerachieved74.5percentedgecoverage
on Zephyr, significantly exceeding AFL++’s 62.1 percent,
and uncovered twice as many unique bugs. Furthermore, it
sustained a throughput of 200 cases per second with only a
modest 5 percent increase in CPU usage, demonstrating its
efficiencyandsuitabilityforresourceconstrainedembedded
deployments.
AllZephyrrelatedmetricscoverage,bugsfound,through-
Fig. 3: Aggregate code coverage across LAVA-M bench-
put, and CPU overhead are included in Table IV for clarity
marks. The Adaptive Fuzzer consistently outperforms base-
and cross-benchmark comparison.
lines.
Mutation efficiency complements this metric by quanti-
C. Crash Forensics and Fault Analysis
fying how many of the generated inputs contribute to new
path discovery. Higher efficiency implies that fewer inputs We performed manual triage of crash inputs using GDB
are needed to reach interesting execution states. and AFL++’s metadata. Table III summarizes distinct fault
c) Temporal Coverage Progression: Figure 4 visual- signals. For example, a segmentation fault in the UART
izes the temporal evolution of coverage. This metric tracks driverwascausedbymalformedFIFOinput,whiletheMod-
how code coverage grows over the course of a fuzzing bus stack triggered assertion violations under malformed
campaign. protocol sequences. However, coverage and crash count do
notfullycapturesemanticexploitability.Futureworkshould
integrate taint tracking or symbolic analysis to differentiate
semantically distinct crash types.
TABLE III: Observed Crash Signals in Zephyr RTOS Com-
ponents
Module FaultType Signal
UARTDriver BufferOverflow SIGSEGV(11)
ModbusStack AssertionViolation SIGABRT(6)
Fig. 4: Temporal code coverage growth across 12-hour UARTDriver PollingMisalignment SIGSEGV(11)
LAVA-M campaigns. Our framework maintains steady ex-
ploration throughout.
It is particularly important in long-duration campaigns,
where conventional fuzzers often plateau early due to local
optima.
Our Adaptive Fuzzer demonstrates a sustained upward
trend, indicating continuous exploration. This behavior
arises from dynamic policy updates and adaptive reward
shaping that steer execution away from redundancy.
Fig. 5: Training curve of PPO agent, showing convergence
d) Time-to-Exploit,MutationEfficiency,andEmbedded
of the clipped surrogate loss.
Evaluation Summary: Time-to-Exploit (TTE) and mutation
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 7

D. Reinforcement Learning Training Dynamics and lack real time system support. In contrast, ICSFuzz
and Fuzzware offer robust capabilities tailored to embed-
To assess the learning behavior of the RL component, we
ded firmware, including peripheral modeling and hardware
tracked PPO’s clipped loss function across training epochs.
abstraction layer (HAL) introspection. Our proposed Adap-
Figure 5 shows that the agent converges within 60 epochs,
tive Fuzzer extends this line of work by incorporating
suggesting the policy has stabilized and learned mutation
real-time reinforcement learning (RL) and deep learning
strategies that generalize across diverse fuzzing states.
(DL) modules compatible with Zephyr RTOS, enabling
efficient fuzzing of microcontroller-based targets and time-
E. Comparative Summary
constrained input handling paths.
Table IV consolidates key metrics across both bench-
TABLE V: Embedded Support Comparison Across Fuzzers
marks. Each metric highlights a core strength of the frame-
work:
Fuzzer Embedded Support
TABLE IV: Summary of Key Performance Metrics on
AFL++ Partial
LAVA-M and Zephyr RTOS Angora No
NEUZZ No
Metric AFL++ Adaptive Gain Fuzzware Yes
ICSFuzz Yes
Coverage(LAVA-M)(%) 65.2 78.5 +20.4%
BugsDetected(LAVA-M) 15 22 +46.7% Adaptive (Ours) Yes
Avg.TTE(s)(LAVA-M) 320 210 –34.4%
MutationEfficiency(%) 18.5 27.3 +47.6%
Coverage(Zephyr)(%) 62.1 74.5 +20.0%
BugsFound(Zephyr) 3 6 +100.0%
Throughput(cases/sec) 120 200 +66.7%
CPUUsage(%) 65 70 +5.0% G. Threats to Validity
- Coverage: Indicates exploration capability. - Bug Our evaluation methodology introduces potential threats
Count: Reflects vulnerabilitydetection power. - TTE: Cap- to validity, which we categorize below:
tures exploit discovery latency. - Throughput: Measures a) Internal Validity: Randomness in mutation and
fuzzing efficiency per resource unit. These comparative re- QEMU’s inherent non-determinism may introduce variance
sultsvalidateourframework’sabilitytoscaleacrossdiverse in results. Although our PPO-based RL agent uses de-
executioncontexts,fromsyntheticbenchmarkstoreal-world terministic updates and fixed reward functions, stochastic
embedded subsystems. effects may still impact reproducibility. We mitigate this by
fixingseeds,stabilizingsystemconfigurations,andapplying
F. Comparison with State-of-the-Art Fuzzers early stopping during PPO training, consistent with prior
work [17], [10].
Figure 6 compares our fuzzer to other state-of-the-art
fuzzers.WhiletoolslikeAngoraandNEUZZshowimprove- b) External Validity: While LAVA-M and Zephyr
ment in user space programs, their lack of embedded sup- RTOS represent realistic and challenging benchmarks, they
port and slower execution limit real time deployment. Our do not capture the full diversity of proprietary embedded
framework combines broad compatibility, high throughput, firmware or RTOS implementations. Moreover, QEMU-
and intelligent test case generation. based emulation lacks full hardware accuracy, poten-
tially overlooking timing or DMA-related bugs [18], [5].
Hardware-in-the-loop (HIL) fuzzing remains an important
direction for future validation.
c) Construct Validity: We employ widely accepted
fuzzing metrics code coverage, crash count, mutation effi-
ciency, and time to exploit. However, these may not fully
capture semantic exploitability. AFL++’s crash deduplica-
tion, for instance, may undercount logically distinct bugs.
Augmenting evaluation with taint tracking or symbolic exe-
cution could improve semantic insight [6], [8].
Fig. 6: Comparison across fuzzers on code coverage, bugs
d) Summary: The Adaptive Fuzzer integrates rein-
found, TTE, and throughput.
forcement learning for mutation scheduling and deep learn-
Table V compares the embedded systems compatibility ing for seed optimization, resulting in measurable gains
acrossstateoftheartfuzzers.WhileAFL++providespartial across all evaluated dimensions. It demonstrates robust em-
supportforembeddedtargetsviaitsQEMUbasedemulation bedded compatibility, scalable throughput, and improved
framework, both Angora [9] and NEUZZ are optimized vulnerability discovery efficiency, validating its suitability
for user space binaries on conventional operating systems for next-generation embedded system security analysis.
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.

---

## Page 8

V. LIMITATIONSANDFUTUREDIRECTIONS fuzzing within continuous integration pipelines, hardware-
in-the-looptesting,andAI-drivenfirmwaresecurityanalysis.
While our framework demonstrates strong empirical per-
formance, several limitations remain:
ACKNOWLEDGMENT
• Emulation Fidelity: Relying on QEMU user-mode
emulation incurs a 15–20% slowdown and may over- This work has received support by the EU Horizon
look hardware-specific faults (e.g., interrupt timing, CooperativeCyberProtectionforModernPowerGrids(CO-
DMA) [7]. COON) Project under Grant agreement no: 101120221.
Future Direction: Employ hardware in the loop (HIL)
fuzzing via SWD/JTAG to capture real-time and low REFERENCES
level behavior.
[1] J. Doe and A. Smith, “A coverage-oriented fuzzing test method for
• Learning Generalization:ThePPOschedulerandDL embeddedfirmware,”IEEETransactionsonComputers,vol.72,no.4,
seed optimizer are tuned for current benchmarks and pp.123–134,2023.
[2] S. Kumar and V. Gupta, “Ecg: Augmenting embedded operating
may not generalize across diverse firmware types.
system fuzzing via llm,” IEEE Transactions on Dependable and
Future Direction: Use meta learning and dynamic re- SecureComputing,vol.20,no.3,pp.210–221,2023.
wardshapingtoenableadaptationacrossheterogeneous [3] S. Kim and J. Park, “Side-channel attacks and unauthorized access
in iot devices,” IEEE Internet of Things Journal, vol. 29, no. 1, pp.
systems [9].
67–79,2022.
• Target Scope: Experiments focus on UART and Mod- [4] M.Iturbe,“Fuzzingtheinternetofthings:Areviewonthetechniques
bus, omitting other subsystems like Bluetooth Low and challenges for efficient vulnerability discovery in embedded
systems,”MondragonUniversityResearchPapers,2021.
Energy stacks, sensors, and file systems.
[5] T. Scharnowski, N. Bars, M. Schloegel, E. Gustafson, M. Muench,
Future Direction: Extend support using protocol aware G. Vigna, C. Kruegel, T. Holz, and A. Abbasi, “Fuzzware: Using
fuzzing with grammar models for broader subsystem precise {MMIO} modeling for effective firmware fuzzing,” in 31st
USENIXSecuritySymposium(USENIXSecurity22),2022,pp.1239–
coverage.
1256.
• BugSemantics:Metricslikecoverageandcrasheslack [6] M. Cook, A. Marnerides, C. Johnson, and D. Pezaros, “A survey
insight into semantic impact or exploitability. on industrial control system digital forensics: Challenges, advances
andfuturedirections,”IEEECommunicationsSurveysandTutorials,
FutureDirection:Incorporatesymbolicreasoning,taint
vol.25,no.3,pp.1705–1747,2023.
analysis, or trace clustering to enhance bug classifica- [7] K. Feng, M. M. Cook, and A. K. Marnerides, “Sizzler: Sequential
tion [18]. fuzzinginladderdiagramsforvulnerabilitydetectionanddiscoveryin
programmable logic controllers,” IEEE Transactions on Information
Addressingtheselimitationswillenhancetheframework’s ForensicsandSecurity,vol.19,pp.1660–1671,2024.
fidelity, adaptability, and semantic awareness, supporting [8] D.Tychalas,H.Benkraouda,andM.Maniatakos,“{ICSFuzz}:Ma-
nipulating{I/Os}andrepurposingbinarycodetoenableinstrumented
secure embedded system testing at scale.
fuzzing in {ICS} control applications,” in 30th USENIX Security
Symposium(USENIXSecurity21),2021,pp.2847–2862.
[9] A.Zhang,Y.Zhang,Y.Xu,C.Wang,andS.Li,“Machinelearning-
VI. CONCLUSION
basedfuzztestingtechniques:Asurvey,”IEEEAccess,2023.
In this work, we proposed an adaptive fuzzing frame- [10] M. Li, H. Zhu, H. Zhang, and J. Liu, “Afl-rl: A reinforcement
learningbasedmutationschedulingoptimizationmethodforfuzzing,”
workthatcombinesReinforcementLearning(RL)andDeep in Proceedings of the 2023 7th International Conference on High
Learning (DL) with the AFL++ fuzzing engine to improve Performance Compilation, Computing and Communications, 2023,
automatedvulnerabilitydetectioninembeddedsystems.Our pp.46–55.
[11] J. Stuby, “Applying machine learning techniques for improving test
approach dynamically guides mutation strategies using a inputgenerationinembeddedfuzzers,”UniversityofStuttgart,2024.
PPO-based RL agent and prioritizes input seeds through [12] M. Tehranipoor, K. Z. Azar, and N. Asadizanjani, “Soc security
a DL-based optimizer, making fuzzing more targeted and
verificationusingfuzz,penetration,andaitesting,”Springer,2024.
[13] M. Muench, D. Nisi, A. Francillon, and D. Balzarotti, “Avatar 2: A
feedback aware. multi-targetorchestrationplatform,”inProc.WorkshopBinaryAnal.
Experimental evaluations on LAVA-M and Zephyr RTOS Res.(ColocatedNDSSSymp.),vol.18,2018,pp.1–11.
[14] P.ChenandH.Chen,“Angora:Efficientfuzzingbyprincipledsearch,”
benchmarks demonstrate that our framework not only out-
in2018IEEESymposiumonSecurityandPrivacy(SP). IEEE,2018,
performs existing fuzzers in terms of raw metrics achieving pp.711–725.
+20% code coverage and reducing time-to-exploit by 34% [15] C. Lyu, S. Ji, C. Zhang, Y. Li, W.-H. Lee, Y. Song, and R. Beyah,
“{MOPT}: Optimized mutation scheduling for fuzzers,” in 28th
but more importantly by highlighting the role of intelligent
USENIXsecuritysymposium(USENIXsecurity19),2019,pp.1949–
input scheduling in uncovering deeply nested and seman- 1966.
tically rich vulnerabilities. Doubling the number of bugs [16] P. Jha, J. Scott, J. S. Ganeshna, M. Singh, and V. Ganesh, “Bertrl-
fuzzer:Abertandorcementlearningbasedfuzzer(studentabstract),”
discovered under Zephyr validates the framework’s real-
in Proceedings of the AAAI Conference on Artificial Intelligence,
world impact on constrained embedded targets. vol.38,no.21,2024,pp.23521–23522.
These findings affirm the novelty and practicality of our [17] K. Bo¨ttinger, P. Godefroid, and R. Singh, “Deep reinforcement
fuzzing,” in 2018 IEEE Security and Privacy Workshops (SPW).
architecture: a lightweight, scalable, and hardware agnostic
IEEE,2018,pp.116–122.
solution that enables fuzzing to move beyond static heuris- [18] J. Yun, F. Rustamov, J. Kim, and Y. Shin, “Fuzzing of embedded
tics. Looking forward, our integration of learning-based systems:Asurvey,”ACMComputingSurveys,2022.
mutation logic lays the groundwork for embedding adaptive
Authorized licensed use limited to: University of Westminster. Downloaded on April 17,2026 at 12:59:14 UTC from IEEE Xplore. Restrictions apply.


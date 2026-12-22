# TorchCAD: A Differentiable Implicit Geometry Kernel

Tim Aebersold, Gerhard Bräunlich, Mark Fuge

ETH Zürich. Preprint, December 22, 2026.

- PDF: https://torchcad.ideal.ethz.ch/paper.pdf
- arXiv: to be added
- Code: https://github.com/IDEALLab/TorchCAD
- Documentation: https://torchcad.ideal.ethz.ch/

**Disclaimer:** This is a preprint and not peer-reviewed yet. We plan to release a version with more thorough experimental evaluation at a later date.

This file is a text version of the PDF. Equations are LaTeX, figures are given by their captions.

## Abstract

CAD is indispensable in engineering and is used, among other things, for interference checks between bodies, face-to-face assembly constraints, tolerance stack-ups, and to export meshes to simulation tools. No current CAD kernel natively provides these capabilities in a differentiable manner, so modern machine learning and optimization pipelines must treat CAD as a black-box evaluator. This is due to the underlying geometry representation: B-rep stores faces and edges but does not lend itself well to automatic differentiation, while F-rep is differentiable and parallelizable but lacks referenceable faces and edges which are crucial in engineering. We present TorchCAD, a code-driven, GPU-accelerated F-rep kernel that identifies faces and edges by tracing their descent in the CSG tree with a continuous, differentiable metric. It provides differentiable face-to-face constraints, mesh extraction with sharp edges and persistent face and edge labels, and solid-to-solid interference checking.

Figure 1: Gallery of Assemblies created with Claude Opus 5.5 in TorchCAD.

## 1 Introduction

With the advent of gradient-based optimization and machine learning, a significant capability gap has emerged. No current CAD kernel with engineering-grade capabilities, which hinge on referenceable edges and faces, is robustly differentiable. Instead, this disconnect is bridged by using CAD kernels as black-box evaluators, *e.g.*, in reinforcement learning or for data generation.

We believe a major reason for this gap is the geometry representation itself. While Boundary Representation (B-rep) natively stores faces and edges that are crucial in drawings, dimensioning, tool paths, tolerancing and assembly mates, it does not lend itself well to automatic differentiation due to its discrete, path-dependent nature. Additionally, references to faces and edges tend to be brittle under parameter changes, making B-rep ill-suited for optimization (we will refer to this later as the *persistent naming problem*).

On the other hand, Function Representation (F-rep) lends itself well to GPU parallelization and automatic differentiation. It has been adopted widely in graphics, topology optimization and learning. But, in CAD for engineering, it is used as a niche complement to B-reps at best partly because, historically, F-rep kernels lack face and edge features altogether.

However! This does not mean that identifying faces is *inherently* impossible in F-rep! In F-rep, solids are typically constructed as Constructive Solid Geometry (CSG). In CSG, the idea of identifying faces on the solid by the leaf they descend from has been around since 1989 [Rossignac and Voelcker 1989]. More recently, this idea has also been used in neural implicits [Guo et al. 2022]. Yet, after almost 40 years, no general-purpose F-rep kernel (that we know of) uses this idea to provide the features that engineers rely on.

**Core Insight.** We build on the same idea as Rossignac and Voelcker [1989]. A CSG tree allows us to trace, for any point on a solid's surface, which leaf that surface descends from. However, our insight is that, instead of a discrete label, one can formulate this as a continuous, differentiable metric. We will later call this metric the *winning margin*, which enables our first two contributions.

**Contributions.** We publish TorchCAD, a code-driven geometry kernel. TorchCAD is differentiable, can process multiple geometries in parallel, and has referenceable faces and edges with these core features:

1. Differentiable residuals for face-to-face constraints (*e.g.*, touch, distance, parallel, angle, coaxial, ...), with robust face selection based on the CSG tree.
2. Differentiable mesh extraction which resolves edges sharply and labels faces and edges by the leaves they descend from. These labels persist under parameter and topology changes.
3. A differentiable metric for solid-to-solid interference that combines an octree-based overlap volume with a deepest-point search to resolve small interference.

We demonstrate each contribution in one case study: face-to-face constraints in the optimization of a tolerance stack-up (Section 7.1), feature meshing in adjoint optimization under topology changes (Section 7.2), and interference checking in the co-design of a part for robotic assembly (Section 7.3).

## 2 Related Work

To provide some context, we now review B-rep and F-rep kernels with a focus on differentiability and the handling of face and edge features. We then briefly turn to code-driven CAD and the requirements it imposes on CAD kernels.

### 2.1 B-Rep Geometry Kernels

Boundary Representation (B-rep) is the standard geometry representation in industrial CAD [Hoffmann and Rossignac 1996] (*e.g.*, Parasolid [Siemens Digital Industries Software 2026d], ACIS [Spatial Corp. (Dassault Systèmes) 2026]) and in open-source kernels (*e.g.*, CadQuery’s and build123d’s OCCT [CadQuery contributors 2026; Maitland 2026; Open Cascade SAS 2026]). B-rep has been particularly successful in the past 40 years in part because it natively stores faces and edges. These are needed in drawings, dimensions, tool paths [Rossignac and Requicha 1999], tolerancing [Requicha 1983] and assembly mates [Willis et al. 2022], all of which are human-intuitive to reference when faces and edges are explicitly selectable [Shapiro 2002].

**Differentiation of B-Rep Geometry.** None of the established B-rep kernels support automatic differentiation. As a workaround, finite differences have been used to pair legacy B-rep kernels with differentiable simulators [Agarwal et al. 2018]. However, for large assemblies this is computationally impractical. A second approach taken in Engineering Sketch Pad (ESP) [Haimes and Dannenhoffer 2013; Dannenhoffer and Haimes 2015] and vCad [Municipal Robotics 2026] uses a B-rep kernel to construct a mesh, then differentiates w.r.t. the mesh. A similar approach has also been used for bidirectional editing [Cascaval et al. 2022]. A third approach, and the one closest to ours, is to implement automatic differentiation at a kernel level as done by Banović *et al.* [Banović et al. 2018; Banović et al. 2024] or, for individual NURBS surfaces with GPU acceleration rather than at a full kernel level, by Prasad et al. [2022].

All three of these approaches share the benefits of B-rep systems (interactively selectable faces) and their downsides: they cannot handle discrete changes in topology, *e.g.*, if a face disappears after parameters are changed. More on this shortly.

**Assembly Constraints.** B-rep kernels typically are accompanied by face-to-face constraint solvers [Siemens Digital Industries Software 2026b; CadQuery contributors 2026]. These do not act on the surface representations directly, but instead build analytical surrogates of the faces (*e.g.*, planes and axes) and solve the assembly face mates for part poses via automatic differentiation [CadQuery contributors 2026] or analytical Jacobians [Westhues and SolveSpace contributors 2026]. In our view, this approach has two limitations:

First, when a component's parameters change, the solver can fail to reference the face needed for a constraint, or silently reference a different one [Cascaval et al. 2023]. This is the widely studied *persistent naming problem* [Capoyleas et al. 1996; Kripac 1997; Marcheix and Pierra 2002] and means that assembly constraints, and face referencing more generally, are brittle under large parameter changes in B-rep.

Second, these solvers typically only solve for the *pose* of assembly components and treat component parameters as fixed [CadQuery contributors 2026; Westhues and SolveSpace contributors 2026]. Without gradients with respect to part parameters, gradient-based solvers cannot use assembly constraints to change part geometry.

### 2.2 F-Rep Geometry Kernels

Function Representation, or F-rep, models a solid as a scalar field $F$. Here, we focus on Signed Distance Fields (SDFs) (see Section 3).[^1] F-rep offers booleans which cannot fail [Pasko and Adzhiev 2004], topology changes without special handling [Osher and Sethian 1988], is watertight by construction [Shapiro 2002], and represents surfaces ($F=0$) to arbitrary precision, even after Booleans [Pasko and Adzhiev 2004].

Because of these advantages, F-rep is now used commercially in engineering [nTop Inc. 2026; Autodesk 2026; LEAP 71 2024; Siemens Digital Industries Software 2026a], but usually only as a complement to B-rep, partly because it lacks explicit, referenceable edges and faces [Autodesk 2026; Shapiro 2002].

**Parallelization and Automatic Differentiation.** Additionally, F-rep lends itself particularly well to GPU parallelization [Keeter 2020]. This is because, in contrast to B-rep, evaluating F-rep geometry amounts to running the same fixed program of elementary tensor operations independently at every query point, with operations and output size that do not depend on the parameters [Keeter 2020]. For this same reason, F-rep is also well-suited to automatic differentiation [Fayolle and Maltsev 2025].

Indeed, differentiable F-rep has been adopted widely, in learned shape representations [Park et al. 2019; Mescheder et al. 2019], structural topology optimization [Guo et al. 2014; Wein et al. 2020; Padhy et al. 2025], reconstruction [Kania et al. 2020; Yu et al. 2022; Garifullin et al. 2026], differentiable rendering [Vicini et al. 2022], and physics simulation [Strecke and Stueckler 2021].

Industrial F-rep kernels such as nTop, PicoGK, Fusion volumetric [nTop Inc. 2026; Autodesk 2026; LEAP 71 2024] do not expose gradients with respect to design parameters. But, in academic circles, there are various existing implementations of differentiable F-rep that are close to our work. For example, PyFRep implements a differentiable F-rep kernel but focuses mostly on field queries themselves and lacks further capabilities [Fayolle and Maltsev 2025], Cadjoint focuses on meshing and simulation [Rehmann 2026], and Libfive and Riso *et al.* demonstrate bidirectional editing [Keeter 2024; Riso et al. 2024].

**Face Identification.** As we will show later, both preserving sharp feature edges in meshing and face-to-face mates (assembly constraints) hinge on robust identification of faces. Unlike B-rep, F-rep does not inherently store faces explicitly [Autodesk 2026]. Faces can, however, be recovered from the CSG tree by tracing which leaf wins each Boolean as demonstrated in classical CSG [Rossignac and Voelcker 1989], B-rep to implicit conversion [Guo et al. 2022], rendering of implicits [Quilez 2026], and feature-preserving meshing [Rehmann 2026]. But in all of these, face identity remains a discrete label, so face attribution cannot itself be differentiated, which is crucial especially for face-to-face assembly constraints as we will show in Section 4.

Figure 2: Geometry code (DSL in .YAML file) is interpreted into a fixed program $T$, which maps spatial queries $\mathbf{x}$ and parameters $\boldsymbol{\theta}$ to the solid field $F$ and, depending on the application, intermediate subfields $f_v$. The program $T$ can be thought of as a CSG tree with booleans $\Pi$, transforms $\psi$, and atomic leaves $\phi_v$.

### 2.3 Geometry-as-Code and Large Language Models

Historically, CAD systems were designed for humans to create, modify, visualize, and annotate geometric representations of solid shapes [Shapiro 2002]. More recently, there has been a shift towards code-driven geometry. Large language models are now trained (via supervised fine-tuning and reinforcement learning [Kolodiazhnyi et al. 2026; Rukhovich et al. 2025; Guan et al. 2025]) to write and edit CAD programs in open-source libraries such as CadQuery, build123d, USD BRep and OpenSCAD [CadQuery contributors 2026; Maitland 2026; NVIDIA Corporation 2026; OpenSCAD contributors 2026] with at least human-level results.

In code-driven CAD, faces are no longer selected interactively by humans, but referenced by name in code. Therefore, clear, LLM-interpretable referencing of features such as faces is essential. Because of the persistent naming problem (Section 2.1), current code-based CAD tools either do not support referencing faces [OpenSCAD contributors 2026], or reference faces through (i) geometric heuristics [CadQuery contributors 2026; Maitland 2026] (*e.g.*, “the face with the largest z-coordinate”), (ii) their position in a face list that can reorder after large parameter changes [NVIDIA Corporation 2026], or (iii) face IDs assigned at runtime [Onshape 2026; Siemens Digital Industries Software 2026c]. Section 3.2 shows how TorchCAD references faces directly based on the structure of the CSG tree instead, with an example of how this leads to increased robustness in the case study in Section 7.2.

**Gap.** There is not yet a generalized CAD kernel, whether closed- or open-source, that is both (i) differentiable and GPU-accelerated *and* (ii) provides capabilities that are critical to engineering design such as persistent identification of faces, meshing and visualization that preserves sharp edges, and assembly constraints. TorchCAD v0.1 is a first step to fill this gap.

## 3 Geometry Representation

**Preliminaries.** We use a Signed Distance Field (SDF) representation according to [Hart 1996; Osher and Fedkiw 2003]. Each solid is represented by a program $T$, which maps spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ and parameters $\boldsymbol{\theta} \in \mathbb{R}^p$ to the signed distance $F$ to the solid’s surface. The solid is the set $S = \{ F\le 0 \}$ with surface $\{ F = 0 \}$. The program $T$ is equivalent to a CSG tree of nodes $v$, with parameters $\boldsymbol{\theta}$ as shown in Figure 2.

In this tree, each node is either an elemental leaf field $f_v = \phi_v(\mathbf{x}, \boldsymbol{\theta})$, or recursively computes a field from its children $c \in \mathcal{C}_v$, either through a boolean $\Pi$ such as min, max, (and their smooth variants [Quilez 2013]) and inverse:

$$
f_v(\mathbf{x}, \boldsymbol{\theta}) = \Pi \big( \{ f_c(\mathbf{x}, \boldsymbol{\theta}) \}_{c \in \mathcal{C}_v} \big)
$$

or a transform $\psi$ of its single child $c$ such as rotation or translation:

$$
f_v(\mathbf{x}, \boldsymbol{\theta})  = f_c(\psi^{-1}\mathbf{x}, \boldsymbol{\theta}) .
$$

The solid’s field $F$ is just the composite field at the root node.

**Atomic Primitives.** We strictly distinguish between *atomic primitives* (*i.e.*, elemental fields, often referred to as *halfspaces* [Hoffmann and Rossignac 1996; Shapiro 2002; Guo et al. 2022]) and *primitives* such as boxes, cylinders, or spheres, whose main function is to serve as helper functions for easier declaration in code. Primitives can consist of multiple atomic leaves $\phi_v(\mathbf{x}, \boldsymbol{\theta})$. For example, a cylinder is assembled through an intersection of flat end caps and an axisymmetric mantle, so it consists of three atomics.[^2] Only atomic primitives can act as leaves $\phi_v(\mathbf{x}, \boldsymbol{\theta})$ of our tree. We label atomics in three categories: flat, axisymmetric, and “freeform”, which will be needed for measuring face-to-face constraints as described in Section 4.

**Kernel.** In our implementation, a Domain-Specific Language (DSL) in YAML files as shown in Figure 2 is interpreted into an executable program $T$ which is CUDA-compiled or executed eagerly in PyTorch. Crucially, *the program* $T$ *does not only return the solid field* $F$ *but also the subfields at any set of nodes* $\mathcal{V}$ *in the CSG tree:*

$$
(\mathbf{x}, \boldsymbol{\theta}) \; \overset{T}{\longmapsto} \; F, \; \; \; \{ f_v \}_{v \in \mathcal{V}}
$$

Via automatic differentiation, gradients can be obtained both with respect to $\mathbf{x}$ and $\boldsymbol{\theta}$:

$$
\nabla_{\mathbf{x}} F, \quad
  \{ \nabla_{\mathbf{x}} f_v \}_{v \in \mathcal{V}}
$$

$$
\frac{\partial F}{\partial \boldsymbol{\theta}}, \quad
  \Big\{ \frac{\partial f_v}{\partial \boldsymbol{\theta}} \Big\}_{v \in \mathcal{V}} .
$$

Automatic differentiation also allows for higher-order gradients in both $\mathbf{x}$ and $\boldsymbol{\theta}$.

**Batching.** In our implementation, the program $T$ can be called using large batches of queries $\Theta = \{\boldsymbol{\theta}_1,\dots,\boldsymbol{\theta}_B\} \in \mathbb{R}^{B\times p}$ and $X = \{\mathbf{x}_1,\dots,\mathbf{x}_N\} \in \mathbb{R}^{N \times 3}$:

$$
(X, \Theta) \overset{T}{\longmapsto} F, \; \{ f_v \}_{v \in \mathcal{V}} \in \mathbb{R}^{B \times N} .
$$

Batched processing allows us to perform GPU-parallelized computation (*e.g.*, of constraint residuals) for many designs $\boldsymbol{\theta}$ simultaneously.

### 3.1 Geometry Definition and Editing via DSL

In the YAML-based DSL, a program declares parameters and shapes where each shape is either a primitive or an operation on other shapes:

`bracket.yaml`

```yaml
params: {boss_r: 0.5}
shapes:
  plate: {type: box,
          size: [2.4, 1.6, 0.4]}
  boss_circle: {type: circle, radius: $boss_r,
                center: [0.35, 0], plane: xy}
  boss: {type: extrude, shape: boss_circle,
         axis: z, min: -0.2, max: 0.6}
  bracket: {type: union, shapes: [plate, boss]}
output: bracket
```

Parameters $\boldsymbol{\theta}$ such as `boss_r` are referenced with `$` and can later be overridden with PyTorch tensors. Programs can import other programs as components in assemblies:

`assembly.yaml`

```yaml
import: {bracket: bracket.yaml, cap: cap.yaml}
```

Then, for usage in Python (*e.g.*, in optimization or training), the program is loaded once:

`optimization.py`

```python
prog = CADProgram.load_from_yaml("assembly.yaml")
```

and can then be evaluated (*i.e.*, call $F(\mathbf{x}, \boldsymbol{\theta})$) for a batch of $B$ parameter values `b_z` at query points $\mathbf{x}$, which evaluates $B$ different geometries in *parallel* in a single call:

`optimization.py`

```python
F = prog.with_params(b_z=b_z)(x)  # F['a']: [B, N]
```

Batching applies to the functionalities that follow below as well. For example, solid-solid interference and face mates can be checked on hundreds of geometries simultaneously on GPU provided enough memory is available.

**DSL Syntax.** In our view, the specifics of the syntax are secondary. We find that LLMs generalize to our syntax given some basic documentation without specific tailoring. Figure 1 shows the breadth of geometries that can be created this way.

### 3.2 Face Attribution

We now introduce a continuous metric to attribute a given point $\mathbf{x}$ on the solid face $\{F=0\}$ to atomic leaves of the tree. This paves the way for face-to-face constraints (Section 4) and sharp-meshing with face and edge labeling (Section 5).

Sharp boolean operations such as $\max(f_c, f_{c'})$ or $\min(f_c, f_{c'})$ do not actually modify the child’s field values. Instead, these merely *select* which child is “passed on” to the next node towards the root of the CSG tree. Consequently, if only sharp boolean operations are used, $F(\mathbf{x})$ is locally the field of *one leaf* that has been passed through a chain of transforms $\Psi_v = \psi_1 \circ \psi_2 \circ \dots$. This leaf has “won” each min or max operation between leaf and root. We call this the *active leaf* $v^*$:[^3]

$$
v^*(\mathbf{x}) \;:\; F(\mathbf{x}, \boldsymbol{\theta}) = \phi_{v^*}(\Psi_{v^*}^{-1}\mathbf{x}, \boldsymbol{\theta})
$$

As discussed in Section 2.2, attributing faces to leaves is not new. Unlike prior work, however, we introduce *a continuous metric* which provides a differentiable measure by how much the active leaf “wins” at any spatial query $\mathbf{x}$. We call this the winning margin.

**Winning Margin.** For a leaf $v$, we trace the booleans $\Pi$ on its path from leaf to root. The winning margin $m_v(\mathbf{x}, \boldsymbol{\theta})$ measures, for a given $\mathbf{x}$, *the smallest amount by which the leaf wins all booleans on this path.* It is positive where $v$ is the active leaf and negative otherwise.

$$
m_v(\mathbf{x}, \boldsymbol{\theta}) = \min_{\Pi \text{ on the path of } v} \;  \Big[ \operatorname{sgn}(\Pi) \big( f_{c'}(\mathbf{x}, \boldsymbol{\theta}) -
  f_c(\mathbf{x}, \boldsymbol{\theta}) \big)  \Big] \tag{1}
$$

where $c$ is the child of $\Pi$ on the path of $v$, $c'$ is its sibling,[^4] and $\operatorname{sgn}(\Pi)$ is $+1$ for min (union) and $-1$ for max (intersection, difference).

**Face and Edge Attribution.** Generally, a *face can be attributed to an atomic leaf* when the transformed leaf’s signed distance field is zero, and when its winning margin is positive:

$$
\begin{aligned}
  \Gamma_v = \{\, \mathbf{x} :\; & \phi_v(\Psi_v^{-1}\mathbf{x}, \boldsymbol{\theta}) = 0, \\
  & m_v(\mathbf{x}, \boldsymbol{\theta}) \ge 0 \,\}
  \end{aligned}
$$

**Edges.** Since an edge is where two faces meet, an edge is where atomic leaves’ transformed SDFs are zero, and where both their winning margins are zero:

$$
\begin{aligned}
  E_{vw} = \{\, \mathbf{x} :\; & \phi_v(\Psi_v^{-1}\mathbf{x}, \boldsymbol{\theta}) = \phi_w(\Psi_w^{-1}\mathbf{x}, \boldsymbol{\theta}) = 0, \\
  & m_v(\mathbf{x}, \boldsymbol{\theta}) = m_w(\mathbf{x}, \boldsymbol{\theta}) = 0 \,\}
  \end{aligned}
$$

Likewise, a corner is a point where three leaves are zero and all their winning margins are zero.

**Example.** For a single union $F = \min(f_1, f_2)$, the winning margin of leaf 1 is:

$$
m_1(\mathbf{x}, \boldsymbol{\theta}) = f_2(\mathbf{x}, \boldsymbol{\theta}) - f_1(\mathbf{x}, \boldsymbol{\theta}) ,
$$

so that the solid’s surface $\{ F(\mathbf{x}) = 0 \}$ is identical to $\{ f_1(\mathbf{x}) = 0\}$ for all $\mathbf{x}$ where $m_1(\mathbf{x}) \ge 0$ as shown in Figure 3.[^5]

Figure 3: Union of $f_1$ (sphere) and $f_2$ (box). Left: $F(\mathbf{x}) = \min(f_1, f_2)$. Center: Winning margin $m_1(\mathbf{x})$. Right: Faces and edges on $\{F=0\}$ attributed via margins: $\Gamma_1$ where $m_1 > 0$, $E_{12}$ where $m_1 = m_2 = 0$.

**Special Case: Smooth Booleans.** Smooth booleans can be useful, especially the cubic SMin [Quilez 2013] which approximates an edge fillet. At a blend $\Pi_\text{SMin}$ with radius $r_\Pi$, we add the term $-r_\Pi$ to Equation (1) when SMin is encountered:

$$
m_v(\mathbf{x}, \boldsymbol{\theta}) = \min_{\Pi \text{ on the path of } v} \Big[ \operatorname{sgn}(\Pi) \big( f_{c'}(\mathbf{x}, \boldsymbol{\theta}) - f_c(\mathbf{x}, \boldsymbol{\theta}) \big) - r_\Pi \Big] \tag{2}
$$

And, since the blend region constitutes its own face, we can also trace its own margin:

$$
m_{\text{blend}}(\mathbf{x}, \boldsymbol{\theta}) = r_\Pi - \lvert f_c(\mathbf{x}, \boldsymbol{\theta}) - f_{c'}(\mathbf{x}, \boldsymbol{\theta}) \rvert
$$

Figure 4: Smooth union of radius $r_\Pi$. The zero line of $m_1$ moves by $r_\Pi$ from the sharp switch line $f_1 = f_2$ (dotted). $\Gamma_\text{blend}$ is the set $\{m_\text{blend} > 0, F = 0\}$.

**Implementation.** In practice, we do not walk the tree any time we want to identify a face. Instead, since $T$ can return any intermediate subfields besides $F$, we set it up to return all fields that Equation (1) needs, in the same forward pass and at about the cost of computing $F$ only. We then compute the margin according to Equations (1) and (2) in parallel, since the order of operations in the minimum over $\Pi$ does not matter. Of course, the winning margin $m_v$ is differentiable w.r.t. $\mathbf{x}$ and $\boldsymbol{\theta}$ via automatic differentiation.

## 4 Face-to-Face Constraint Residuals

TorchCAD builds face-to-face constraints directly on the face attribution discussed in Section 3. Constraints such as touch, distance or angle are declared in the YAML DSL and evaluated jointly with a single call: `prog.evaluate_constraints()`. This call does *not solve* these constraints. Instead, it returns two *differentiable* quantities for each constraint. The residual $R_{vw}$ measures the relation between the two faces (*e.g.*, their distance or the angle between their normals). The exposure $M_{vw}$ is the lesser of the two faces' best winning margins. Both are evaluated on point sets $\mathcal{X}_v$ and $\mathcal{X}_w$ of the leaves:

$$
\begin{aligned}
R_{vw} &= R(\mathcal{X}_v, \mathcal{X}_w, \boldsymbol{\theta}) \\
  M_{vw} &= \min_{u \in \{v,w\}} \, \max_{\mathbf{x} \in \mathcal{X}_u} m_u(\mathbf{x}, \boldsymbol{\theta})
\end{aligned}
$$

$M_{vw}$ is always used as an inequality $M_{vw} \ge 0$. Intuitively, this expresses that the referenced face should exist where the constraint is measured. $M_{vw} < 0$ measures by how much a referenced face is buried under competing atomic leaves. Since $M_{vw}$ is continuous and differentiable, assembly constraints can natively handle referencing of faces which are currently not on the solid's surface. How the point sets $\mathcal{X}_v$ and $\mathcal{X}_w$ are found depends on the type of constraint, which we discuss in Section 4.1.

The system of residuals of all face-to-face constraints can then be solved (*e.g.*, with a Newton-type solver), used directly in training losses, or used as a differentiable acceptance criterion in tolerance stack-ups (as in the case study in Section 7.1).

### 4.1 Point Sets and Inner Search

We distinguish two categories of constraints by how we find the point sets $\mathcal{X}_v$ and $\mathcal{X}_w$.

**Whole-Face Constraints.** In this category, the relation between faces is independent of the location of the measurement. For example, parallelism of two flat faces or the angle between two cylinders’ axes can be measured anywhere on the faces. For these constraints, $\mathcal{X}_v$ (and $\mathcal{X}_w$, respectively) are found by starting from a grid of points near face $v$ and pulling each seed onto its exposed part of the face (towards higher margin) as shown in Figure 5a). We then evaluate $R_{vw}$ at the mean $\bar{\mathbf{x}}_v$ (Figure 5b), and $M_{vw}$ on the whole face. If an atomic leaf is “buried” so that no seed can reach an exposed part, then $M_{vw} < 0$ as shown in Figure 5c).

**Closest-Point Constraints.** For this type of constraints, the relation of interest depends on where it is measured. For example, the minimum distance between a curved and a flat face is sensitive to measurement location. Here, each point set consists of a single point, $\mathcal{X}_{v/w} = \{ \mathbf{x}_{v/w}^* \}$, which we find with a constrained inner search that starts from the on-face seeds (Figure 5d). In practice, the closest-point constraints shown in Table 1 all require finding the closest pair, so for all of these we minimize $1/2 \lVert\mathbf{x}_v - \mathbf{x}_w\rVert$ subject to $\phi_v(\mathbf{x}_v) = \phi_w(\mathbf{x}_w) = 0$ and $m_v(\mathbf{x}_v) \geq 0, m_w(\mathbf{x}_w) \geq 0$. We use Sequential Quadratic Programming (SQP) for this inner optimization. Then, once $\mathbf{x}_v^*$ and $\mathbf{x}_w^*$ are found, we return $R_{vw}$ and $M_{vw}$ at $\mathbf{x}_v^{*}, \mathbf{x}_w^{*}$.

Figure 5: Face-to-face constraint residual search. Top row: Whole-face constraints. (d): Closest-point constraints require an additional constrained search of closest pair.

### 4.2 Overview of Implemented Face-to-Face Constraints

| Constraint | Faces | Eq. / Ineq. |
|---|---|---|
| Touch | flat | 3 / – |
| Align | flat | 3 / – |
| Parallel | flat, axial | 1–2 / – |
| Perpendicular | flat, axial | 1–2 / – |
| Angle | flat, axial | 1 / – |
| Coaxial | axial | 4 / – |
| Distance | flat, axial | 2–3 / – |
| Gap | flat | 2 / 1–2 |
| Seat (3-2-1) | 3$\times$flat | 6 / – |
| Distance$^{\star}$ | flat, axial, freeform | 1 / – |
| Tangent$^{\star}$ | flat, axial, freeform$^{\dagger}$ | 2–3 / 0–1 |
| Gap$^{\star}$ | flat, axial, freeform$^{\dagger}$ | – / 1 |

$^{\dagger}$ Not both faces flat.

Table 1: Face-to-face constraints in TorchCAD between flat, axial and freeform faces, with the number of equality / inequality components of $R_{vw}$. Each constraint adds the exposure inequality $M_{vw} \geq 0$: *somewhere* on each face for whole-face constraints, and *at* the closest pair for closest-point constraints ($\star$).

Once the point sets $\mathcal{X}_{v/w}^*$ are found, we measure the quantity of interest, typically a distance or angle or both. Table 1 shows an overview of the face-to-face constraints currently implemented in TorchCAD.

**Normal and Axis.** To measure angles on flat and curved faces, we use face normals directly from the leaf’s transformed field:

$$
\mathbf{n}_v = \frac{\nabla \phi_v (\Psi_v^{-1} \mathbf{x})}{\left\| \nabla \phi_v (\Psi_v^{-1} \mathbf{x}) \right\|}
$$

For the cases where angles or distances between axes are needed, which is typical for axisymmetric faces, we also carry an “axis” datum $\mathbf{a}_v$, which is also mapped to world coordinates via $\Psi_v$ to evaluate constraints.

**Gradients.** We implicitly differentiate $R_{vw}$ and $M_{vw}$ at the found sets $\mathcal{X}_{v/w}^*$ and never backpropagate through the inner search for the sets themselves:

$$
\frac{\mathrm{d} R_{vw}}{\mathrm{d} \boldsymbol{\theta}}\bigg|_{\mathcal{X}_v^*, \mathcal{X}_w^*}, \quad \frac{\mathrm{d} M_{vw}}{\mathrm{d} \boldsymbol{\theta}}\bigg|_{\mathcal{X}_v^*,
  \mathcal{X}_w^*}
$$

Having gradients allows us to then *solve* $R_{vw}$ and $M_{vw}$ using Newton-style projection or gradient descent. The outcome is very similar to typical B-rep CAD systems with assembly constraint solvers, except that the solve takes place *directly on the F-rep geometry representation* (with the exception of the axis datum).

### 4.3 Robust Referencing

A touch constraint between two components can be declared as:

`mate.yaml`

```yaml
constraints:
  b_on_a: {type: touch,
           face_a: plate/top, face_b: block/bottom}
```

Each face is referenced by a path `shape/face`, where primitives and operations name faces by default (*e.g.*, `top` and `bottom` for a box, or `start` and `end` for an extrude). Then, face-to-face constraints can be evaluated for a batch of geometries:

`optimization.py`

```python
R = prog.with_params(b_z=b_z).evaluate_constraints()
```

Unlike constraints in B-rep kernels, these residuals are well-defined even when a referenced face is buried or absent, because each face is named and referenced by its leaf in the CSG tree. Thus, $R_{vw}$ and $M_{vw}$ are well-defined for all $\boldsymbol{\theta}$, independent of topological state, *i.e.*, faces can also be referenced if they don’t currently “exist”. Changes in topology are therefore no inherent issue in TorchCAD, except that they might be associated with discontinuous gradients.

## 5 Meshing

Figure 6: Overview of Feature Meshing. A DMC base mesh is labelled by face descent. Then, edge midpoints of ambiguous elements are split and solved onto edges and corners, and the mesh is rebuilt locally. The final feature mesh's labeled edges and faces derive their names directly from geometry code.

One important function of CAD is to pass on meshes to simulators, *e.g.*, for physics simulation. And, even though direct rendering is common with SDFs [Hart 1996; Keeter 2020; Keeter 2026], in TorchCAD we visualize solids by rendering meshes using PyVista [Sullivan and Kaszynski 2019]. In mesh extraction, we are typically looking to find the zero-level set $F = 0$ as a surface mesh $\mathcal{M}$ of points $\mathbf{p}_i$ (also referred to as *nodes* or *vertices*). Typically, this is done using marching cubes [Lorensen and Cline 1987] or Dual Marching Cubes (DMC) [Nielson 2004]. Dual Contouring (DC) [Ju et al. 2002] and extended marching cubes [Kobbelt et al. 2001] also use the field normals $\nabla F$ and a small linearized solve to place vertices on sharp edges. More recent meshing algorithms leverage automatic differentiability to allow gradient-based optimization of the underlying field $F$ [Remelli et al. 2020; Shen et al. 2021; Shen et al. 2023; Binninger et al. 2025].

However, all these only operate on a monolithic field $F$, since this is typically assumed to be all that is available. As a result, $\mathcal{M}$ is always a monolithic surface, *i.e.*, there are no selectable faces and edges as there would be in B-rep CAD tools. In contrast, TorchCAD also exposes the leaf fields $\phi_v(\mathbf{x}, \boldsymbol{\theta})$ and their margins $m_v(\mathbf{x}, \boldsymbol{\theta})$ as described in Section 3.2. We can use this comparatively rich information for two purposes:

(i) *Labeled faces and edges:* Each mesh point $\mathbf{p}_i$ is assigned to the leaf $v$ whose margin is positive. Points on edges are assigned to two leaves, and points on corners to three.

(ii) *Well-conditioned sharp edge search:* Locating a sharp edge in only $F$ requires finding a crease in the composite field. Dual Contouring tackles this by approximating the location of this crease from surface normals. However, with the leaf fields and margins available, an edge can instead be found as the intersection of two smooth faces. This makes for a well-conditioned search. Similar ideas have previously been leveraged in B-rep CSG by Requicha and Voelcker [1985] and in implicit surface networks [Du et al. 2022; Ju et al. 2024].

In practice, we first extract an initial base mesh with DMC. Then, labeling and edge finding act on this base mesh. Figure 6 provides a rough overview.

**Marching Cubes with Octree.** We extract the initial mesh with dual marching cubes [Nielson 2004], but dual contouring [Ju et al. 2002] itself is not used at this stage. DC is not needed since the edges are found in a later step. To avoid the cubic cost of a dense grid at fine resolution, we use an octree similar to the one in solid-to-solid interference checking (see Section 6). Here, the octree splits a cell $C$ with center $\mathbf{x}_C$ and half-diagonal $r_C$ only if it can contain the surface:

$$
\lvert F(\mathbf{x}_C) \rvert \leq L \cdot r_C
$$

where we use $L = 1.1$ by default and raise $L$ automatically on fields that are not eikonal. This meshing algorithm is also available as a standalone function in TorchCAD as `prog.mesh(surface='dmc')` and returns a surface mesh.[^6] This mesh has no face or edge labels, and beveled edges as shown in Figure 6.

### 5.1 Feature Meshing

Given a DMC base mesh, we first use 1–3 Newton steps to refine each point $\mathbf{p}_i$ onto the surface $F = 0$.

**Label.** We then assign each point $\mathbf{p}_i$ the leaf $v$ whose margin is positive, *i.e.*, $m_v(\mathbf{p}_i) > 0$, and write $\mathbf{p}_v$ for a point assigned to leaf $v$. This is equivalent to face ownership as described in Section 3.2.

**Solve onto Edges.** As illustrated in Figure 6, some mesh elements cannot be attributed unambiguously to a single leaf because their three vertices $\mathbf{p}_i$ do not all belong to the same leaf. For such an element, we search for two *new* points $\mathbf{p}_{vw}$ starting on the midpoints of both ambiguous mesh edges and project them onto the solid's edge by solving this system:[^7]

$$
\text{find} \quad \mathbf{p}_{vw} \quad \text{s.t.:} \quad
  \begin{pmatrix}
    \phi_v(\Psi_v^{-1}\mathbf{p}_{vw}) \\
    m_v(\mathbf{p}_{vw}) - m_w(\mathbf{p}_{vw})
  \end{pmatrix} = \mathbf{0} \tag{3}
$$

In the special case of a corner element, all three vertices are attributed to a different leaf. In this case, we split the mesh edges and solve for $\mathbf{p}_{uv}$, $\mathbf{p}_{vw}$, and $\mathbf{p}_{uw}$ normally using Equation (3), but we additionally solve for the corner itself, starting at the center of the element, by adding one additional margin row for leaf $u$:

$$
\text{find} \quad \mathbf{p}_{uvw} \quad \text{s.t.:} \quad
  \begin{pmatrix}
    \phi_u(\Psi_u^{-1}\mathbf{p}_{uvw}) \\
    m_u(\mathbf{p}_{uvw}) - m_v(\mathbf{p}_{uvw}) \\
    m_u(\mathbf{p}_{uvw}) - m_w(\mathbf{p}_{uvw})
  \end{pmatrix} = \mathbf{0} \tag{4}
$$

All these systems are solved in parallel using Gauss–Newton projection with a minimum-norm step, which is possible because the winning margin is continuous and differentiable in $\mathbf{x}$. The points (shown in red in Figure 6) then lie exactly on the edges $E_{vw}$, or on corners.

Figure 7: Splitting of mesh elements.

**Split at Edges.** We then split the ambiguous mesh elements according to fixed templates as shown in Figure 7. A triangle with vertices belonging to two different leaves becomes one triangle on the side of the lone leaf point and two triangles on the other side, and a corner triangle becomes a fan of six triangles around $\mathbf{p}_{uvw}$.

**Refine and Relax.** We then do a series of clean-up steps. We split edges longer than two cells of the base grid (or $4/3$ cells along sharp features [Botsch and Kobbelt 2004]), flip edges to remove thin triangles [Dyer et al. 2007], apply relaxation near sharp edges [Botsch et al. 2010], and repair inverted (*i.e.*, wrong normal) mesh elements [Hoppe et al. 1993; Escobar et al. 2003; Garanzha et al. 2021].

**Mesh Result.** Meshing with feature extraction returns a single triangle mesh per solid with labels:

`meshing.py`

```python
MeshResult = prog.feature_mesh(resolution=48)
```

where each triangle mesh element has one, each edge one or two, and each point one, two, three or more face labels. As described earlier, face labels are assigned from persistent atomic labels that do not depend on parameters $\boldsymbol{\theta}$, only on the defined structure of the CSG program $T$.

**Differentiability.** Since the meshing involves discrete steps such as splitting of cells, we compute the mesh with the gradients relative to $\boldsymbol{\theta}$ detached, then reattach gradients in a separate step. We do this by evaluating the field once more at the final mesh with gradients enabled, *i.e.*, $\partial \mathbf{p}_i / \partial \boldsymbol{\theta}$ is attached to each mesh vertex by implicit differentiation [Remelli et al. 2020; Osher and Sethian 1988]. To get correct gradients at edges and corners, we can not simply backpropagate at these locations $\mathbf{p}_i$. This is because edges and corners adhere to multiple faces and, therefore, the gradients on edges and corners are ill-defined. Instead, we use the following technique on the entire mesh. Since every mesh element $k$ lies on a single face $v$, we can safely compute the normal $\nabla f_v(\mathbf{c}_k) = \nabla F(\mathbf{c}_k)$ and sensitivity $\partial f_v(\mathbf{c}_k) / \partial \boldsymbol{\theta}$ at the element centroids $\mathbf{c}_k$. Then, since we are interested in the gradients at nodes $\mathbf{p}_i$, and only in the component normal to the surface, we solve the following system over the elements $\mathcal{N}(i)$ adjacent to $\mathbf{p}_i$:

$$
\nabla F(\mathbf{c}_k) \cdot \frac{\partial \mathbf{p}_i}{\partial \boldsymbol{\theta}} = -\frac{\partial F}{\partial \boldsymbol{\theta}}(\mathbf{c}_k) \quad \text{for all } k \in \mathcal{N}(i)
$$

Typically, a node $\mathbf{p}_i$ is bordered by 6 triangular elements, *i.e.*, this system usually has 6 equations. It is usually underdetermined, with rank 1 for nodes in a face, rank 2 for nodes on an edge as shown in Figure 8, and rank 3 on corners. We solve the system with least squares similar to DC [Ju et al. 2002] with a small minimum-distance regularizer to ensure invertibility of the system. Note that, usually, $\lVert \nabla F \rVert = 1$.

Figure 8: Least squares solve to determine the gradient $\partial \mathbf{p}_i / \partial \boldsymbol{\theta}$ for a mesh vertex on a sharp feature edge.

**Physical Properties.** Since the mesh is differentiable with respect to the parameters, so are quantities derived from it. For example, mass properties (mass, center of gravity, inertia), volume, and surface area can be evaluated as follows:

`properties.py`

```python
MeshResult = prog.mesh()  # one mesh per body
m = prog.mass_properties()  # meshes each part itself
V = prog.compute_volume(MeshResult)  # [B] per body
A = prog.compute_surface_area(MeshResult)
```

## 6 Solid-to-Solid Interference Checking

Differentiable interference measures are common in robotics [Ratliff et al. 2009; Zucker et al. 2013], design optimization [Dunn et al. 2024; Fletcher et al. 2026], and physics simulation [Macklin et al. 2020]. But these approaches use an explicit representation of the surface of one body (A) in the form of points or mesh elements and evaluate it in the signed distance field of the other body (B). In our case, both bodies are available as fields, and zero-level set extraction would add an extra step and possibly incur a discretization loss. Instead, we directly discretize the volume in which the bodies can interfere, based on the fields of both bodies. We use an octree to avoid the cubic cost of fine resolutions. Here, in solid-to-solid interference checking, we only use the composite fields $F_A$ and $F_B$ of the two bodies and make no use of subfields $f_v$ and margins $m_v$. The constraint is declared in the YAML DSL, similar to face-to-face constraints (Section 4), except that here entire solids are referenced:

`interference.yaml`

```yaml
constraints:
  b_clear: {type: interference, bodies: [b, a],
            clearance: 0.05, resolution: 32}
```

This check returns a scalar inequality $Q_{AB}$ per pair $A$-$B$. $Q_{AB}$ is zero when the bodies do not interfere and positive when they do. The `resolution` argument controls the number of cells per axis at the finest level of the octree. The optional `clearance` $c$ is an extra gap to maintain between the bodies, which we implement by inflating each body by half of it, *i.e.*, by using the fields $F_A - c/2$ and $F_B - c/2$. The constraint can then be evaluated online for a batch of geometries like:

`optimization.py`

```python
Q_ab = prog.with_params(b_x=b_x).evaluate_interferences()
```

Internally, the metric $Q_{AB}$ consists of two terms, each with its own strengths.

**Integral Over Interference Depth.** The first term integrates the interference depth over the search domain:

$$
V_{AB} = \int_{\Omega} \frac{(-F_A)^{+}\,(-F_B)^{+}}{s \cdot \tanh\!\big(((-F_A)^{+} + (-F_B)^{+})/s\big)}\,\mathrm{d}\mathbf{x}
$$

where $(\cdot)^+ = \max(\cdot, 0)$, $\Omega$ is the search domain (the bounds of the program), and $s$ is the final cell width of the octree. Here, $(-F_A(\mathbf{x}))^+$ is the depth of a point inside body A, and zero outside.

We arrived at this integrand after experimenting with several simpler forms. It has four properties we found necessary in practice: (i) It is monotone so that more interference strictly increases $V_{AB}$. (ii) It is zero when there is no interference because $(-F_A)^+ (-F_B)^+ = 0$ for every point that is not inside both bodies simultaneously. (iii) For shallow interference, the integrand is approximately $(-F_A)^+ (-F_B)^+ / \allowbreak ((-F_A)^+ + (-F_B)^+)$ which is linear in depth. This avoids vanishing gradients near zero interference. (iv) For large penetration depths, $\tanh \approx 1$ prevents the integrand from saturating. Thanks to this, a thin wall B deep inside a body A still provides a useful restoring signal. Figure 9a) shows how, in practice, $V_{AB}$ is integrated using an octree in interference regions.

**Why not just integrate the interference volume?.** This would only provide gradient at the boundary of the interference volume, making it sensitive to discretization and other failure modes (*e.g.*, no restoring gradient when one solid lies fully inside the other).

**Octree.** We evaluate the integral on an octree, which requires far fewer evaluations of $T$ than a dense grid. A cell $C$ with center $\mathbf{x}_C$ and half-diagonal $r_C$ is split when it can contain a point of $A \cap B$ and a surface of A or B:

$$
\begin{aligned}
    \max\big(F_A(\mathbf{x}_C),\, F_B(\mathbf{x}_C)\big) &\leq L \cdot r_C \quad \text{and} \\
    \min\big(\lvert F_A(\mathbf{x}_C)\rvert,\, \lvert F_B(\mathbf{x}_C)\rvert\big) &\leq L \cdot r_C
  \end{aligned}
$$

where we use $L = 1.2$ as a conservative Lipschitz bound. Due to this global search, $V_{AB}$ does not miss interference within the search domain that is larger than a cell. However, this approach is unsuitable for detecting small interference, since this would require an arbitrarily fine octree resolution.

**Deepest Interference.** The second term resolves this issue by measuring the depth of the deepest point that is inside both bodies:

$$
D_{AB} = \Big( -\mathop{\widetilde{\min}}\limits_{\mathbf{x} \in \Omega}\, \max\big(F_A(\mathbf{x}), F_B(\mathbf{x})\big) \Big)^{+}
$$

where, in practice, the minimum over $\Omega$ is found by using the octree cells from $V_{AB}$ as seeds and running a first-order solve that is bounded within each seed cell. We then combine the depths found in these cells into a depth-weighted mean (for continuous gradients) denoted as $\widetilde{\min}$, which is dominated by the deepest cell shown in Figure 9b). Unlike $V_{AB}$, this term is exact for interference smaller than a cell, independent of the octree resolution.

**Why not use this term alone?.** Of course, one could circumvent the octree entirely, seed random points, and only use $D_{AB}$. However, we found that, first, a global search from random seeds is susceptible to local minima, and, second, there are many situations where $D_{AB}$ exhibits vanishing gradients, especially when a solid A penetrates a thin-walled object B. Then, $D_{AB}$ is bounded by half the wall thickness of B, so no movement of A improves it. $V_{AB}$ instead provides a useful gradient in this case as described in (iv).

Figure 9: Interference metric. (a): integral $V_{AB}$ over octree cells. (b): deepest point search for $D_{AB}$ in octree cells, which detects shallow interference.

**Metric.** The two terms are then added like:

$$
Q_{AB} = V_{AB} + s^3 D_{AB}
$$

where the factor $s^3$ synchronizes units (since $V_{AB}$ is the volume integral of a depth), and effectively makes the second term act like a single additional octree cell at depth $D_{AB}$.

This metric can also enforce that a part is fully contained within another by measuring its interference with the inverse of the enclosing solid. Additionally, interference can also be checked along a motion path, *e.g.*, for the insertion of a part during assembly (Section 7.3). This constraint must reference a declared path (linear, Bézier, or B-spline) with explicit parameters:

`interference.yaml`

```yaml
paths:
  slide: {type: linear, shape: b,
          translate_by: [1, 0, 0]}
constraints:
  b_slides: {type: interference, bodies: [b, a],
             resolution: 32, path: slide}
```

In this case, we evaluate the integration using a *hexadecatree* to account for the additional dimensions of the body's location along the path. Currently, only one body at a time can move.

**Differentiability.** We do not backpropagate through the octree or the search. Instead, $Q_{AB}$ is differentiated at the found cells and points. For $V_{AB}$, no boundary term is needed because the integrand vanishes on the outline of the interference region.

## 7 Case Studies

Below, we provide three brief demonstrations of TorchCAD's capabilities in statistical tolerancing, optimization with differentiable simulators, and co-design between design and assembly.

### 7.1 Differentiable Optimization of Tolerance Stack-Up

Any manufactured part inevitably deviates from its nominal dimensions. In multi-part assemblies, assemblability and functional requirements rely on a non-trivial geometric interplay between these deviations (typically referred to as a *tolerance stack-up* or *loop*). In statistical tolerancing [Hong and Chang 2002], manufacturing deviations are treated as random variables (specified by tolerances $\sigma$) in order to analyze [Chase and Parkinson 1991] and optimize [Hong and Chang 2002] tolerance stack-ups. Optimization is typically in the form of tolerance allocation: find the loosest possible tolerances (and thus lowest manufacturing cost), subject to functional requirements.

Typically, tolerance stack-ups are modeled in one of two ways. First, analytical methods such as root sum squares [Chase and Parkinson 1991], the method of moments [Evans 1975], or FORM [Hasofer and Lind 1974] approximate the stack-up with a low-order expansion around a single design point. These are cheap and provide sensitivities in closed form, but are not suited to strongly nonlinear stack-ups, *e.g.*, with interacting tolerances or deviation-dependent mating of parts.

To avoid these assumptions, Monte Carlo (MC) sampling draws deviations randomly, and each sampled assembly is solved (*e.g.*, for its face-to-face mates) and checked against functional requirements on a simplified model derived from B-rep geometry. Then, the failure probability is estimated with the fraction of samples which do not satisfy these requirements:

$$
P_f \approx \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\{g(\mathbf{d}_i) \le 0\}
$$

where $g(\mathbf{d}_i) \le 0$ marks a sampled assembly $\mathbf{d}_i$ that fails. MC is standard in industrial tools [Dimensional Control Systems 2026; Siemens Digital Industries Software 2026e], but these simplified models typically provide no gradients w.r.t. nominal design parameters $\boldsymbol{\theta}$ and tolerances $\sigma$. MC-based tolerance allocation therefore relies on gradient-free optimizers such as genetic algorithms [Lee and Johnson 1993; Hallmann et al. 2020], on surrogate models [Roth et al. 2024], or on obtaining gradients via finite differences, all of which scale poorly with the number of tolerances.

Figure 10: Tolerance allocation for LiDAR module. MC sampling of random deviations, with subsequent parallel assembly mate solve and ray tracing. Optimization of $\sigma$ (loosest tolerances that satisfy a maximum failure probability $P_f \le 10^{-2}$). $P_f$ can be backpropagated through the geometry checking due to TorchCAD's differentiability.

Figure 12: Cold plate optimization. TorchCAD naturally handles topology changes, here the closure of channels 7, 6 and 2 between iterations 5 and 9.

**LiDAR Case Study.** Here, we demonstrate how TorchCAD can be applied to an application ill-covered by current tools: tolerance allocation for a non-linear, high-dimensional tolerance stack-up of a LiDAR optical module [Pennecot et al. 2014]. The assembly has four components which are seated 3-2-1 [Cai et al. 1996] by face mates (as described in Section 4) with an LM solver [Levenberg 1944; Marquardt 1963]. Then, light rays are traced through the assembled module (via the TorchCAD function `prog.ray_cast()`). A design is classified as “failure” if the assembly is not resolvable or if it violates a functional requirement (*e.g.*, Tx beam that misses pointing target or clips the aperture, or Rx receiving spot that is too large or off the detector). The estimated failure probability, which acts as a constraint in the overall optimization as shown in Figure 10, is then differentiated with respect to the tolerances:

$$
\frac{\partial P_f}{\partial \sigma_j} \approx -\frac{1}{N\tau} \sum_{i=1}^{N} \mathcal{S}'\!\left(-\frac{g(\mathbf{d}_i)}{\tau}\right) \frac{\partial g(\mathbf{d}_i)}{\partial d_j}\, u_{ij} \tag{5}
$$

where $\mathcal{S}$ is a sigmoid (due to smoothing with $\tau$), and $g(\mathbf{d}_i) = \min\big(g^\text{fit}(\mathbf{d}_i), g^\text{ray}(\mathbf{d}_i)\big)$ is the overall continuous failure classifier. $\partial g / \partial d_j$ is obtained via backpropagation through the ray casting and via the implicit function theorem [Krantz and Parks 2013] at the mate solution. In TorchCAD, backpropagation only adds negligible compute compared to the forward computations on geometry (*e.g.*, the search for evaluation points $\mathcal{X}_i, \mathcal{X}_j$ for face mates as described in Section 4.1, which is not backpropagated through). MC also benefits strongly from GPU-parallel evaluation of a batch of designs at once.

**Comparison.** We compare backpropagation through TorchCAD with a likelihood-ratio estimator [Glynn 1990; Kleijnen and Rubinstein 1996]:

$$
\frac{\partial P_f}{\partial \sigma_j} \approx \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\{g(\mathbf{d}_i) \le 0\}\, \frac{u_{ij}^2 - 1}{\sigma_j} \tag{6}
$$

Figure 11 shows that, when gradients are obtained via the chain rule with TorchCAD, as in Equation (5), the optimization reaches the target of $P_f$ within 30 iterations, whereas the likelihood-ratio gradients (Equation (6)) are noisy [Mohamed et al. 2020] and therefore the optimizer remains stuck at large violations.

Figure 11: Optimization in Figure 10 with 30 MMA [Svanberg 1987] iterations. Chain rule through TorchCAD (blue) provides usable gradients, while for non-differentiable geometry a noisy likelihood-ratio estimator must be used.

### 7.2 Geometry Generation for Differentiable Simulators

In engineering, many designs are optimized against a physics simulation. Gradients of simulation objectives with respect to the design are classically obtained via the adjoint method, at the cost of roughly one additional solve, independent of the number of design variables. This makes gradient-based optimization particularly suited to high-dimensional problems [Pironneau 1974; Jameson 1988; Giles and Pierce 2000]. More recently, simulators have also been implemented in automatic differentiation frameworks such as PyTorch [Paszke et al. 2019] or JAX [Bradbury et al. 2018], *e.g.*, Jax Fluids [Bezgin et al. 2023], TorchFEM [Meyer 2025] and JaxFEM [Xue et al. 2023], or, for FEniCS, dolfin-adjoint [Farrell et al. 2013]. These solvers usually do not handle geometry generation itself. For this, there are two options. (i) Parametric B-rep CAD provides human-interpretable design parameters (*e.g.*, “width of fluid channel 7”) and named faces. As described earlier, shape gradients can be obtained via design velocities [Robinson et al. 2012] or by differentiating the kernel itself [Banović et al. 2018], but B-rep remains brittle to topology changes. (ii) Density-based and level-set topology optimization [Bendsøe and Sigmund 2003; Allaire et al. 2004; Wang et al. 2003] naturally handles topology changes and is natively differentiable [Sigmund 2001]. However, these methods typically operate on a field without human-interpretable design parameters, straightforward methods to constrain designs (*e.g.*, to faces that are manufacturable) or referenceable faces and edges. Instead, TorchCAD combines strengths from both approaches. It handles topology changes robustly and is differentiable, but offers the features classically reserved to B-rep.

**Cold Plate Case Study.** Figure 12 shows the optimization of a parallel-channel cold plate. Free design parameters are the widths $w_1, \dots, w_7$ of the coolant channels. We model the coolant as a 2.5D Hele-Shaw flow [Hele-Shaw 1898]. The plate is meshed by isosurface stuffing [Labelle and Shewchuk 2007] using `prog.volume_mesh()` and solved for steady heat conduction with TorchFEM [Meyer 2025]. We minimize the power-weighted mean chip temperature $J = \sum_c P_c \bar{T}_c / \sum_c P_c$ at constant coolant volume, where $P_c$ is the power of chip $c$ and $\bar{T}_c$ its mean temperature. In this example, the objective provides a strong incentive to cool the SoC due to its high power output. In conjunction with the constant coolant volume constraint, this objective causes channels further away from the SoC to *close entirely*.[^8] Figure 13 illustrates how TorchCAD handles changing topology naturally, including persistent face naming that is independent of topology.

Figure 13: Persistent face naming before and after topology changes. TorchCAD does not suffer from the persistent naming problem since face names are derived statically from tree leaves. In this case “start” refers to the start face of an extrude, which was used to cut these fluid channels.

**Mesh-Free Solvers.** Implicits are also naturally suited to mesh-free solvers, such as Differentiable Walk on Stars for thermal simulations [Sawhney et al. 2023; Miller et al. 2024]. Figure 14 compares the gradients obtained via differentiable isosurface stuffing and TorchFEM with DWoSt simulation directly on the SDF representation before and after channel closure.

Figure 14: FEM and DWoSt gradients of the physics objective with respect to the channel widths. Once channels 2, 6, and 7 are closed, they provide no gradient.

### 7.3 Co-Optimization of Robotic Assembly and Part Design

In our view, what is often neglected when parts undergo gradient-based optimization, and what is often only considered implicitly, is *assemblability*: can a design even be assembled? Often, this leads to repeated loops between component-level design and assembly planning. However, it has been shown previously in both robotics and engineering design that optimizing motion and components in sequence is suboptimal compared to co-optimization [Allison and Herber 2014; Ha et al. 2018]. But jointly optimizing motion and the designs of the parts *being manipulated* (as opposed to jointly optimizing the shape of the robots themselves [Xu et al. 2021]) remains largely unexplored. Existing work modifies only either geometry given fixed motion [Tozoni et al. 2021; Morris and Behandish 2022], or assembly (sequence, trajectories, and grip) given fixed geometry [Tian et al. 2024; Tian et al. 2025]. (In line with this, differentiable robotics simulators [Freeman et al. 2021; Google DeepMind 2026; Werling et al. 2021] all treat components as rigid bodies with fixed primitive or mesh geometry.) Previous work by Schlafly et al. [2026] combines assembly planning and component re-design, but does not (yet) account for swept-volume clearances, which were identified as a main cause of assembly failures.

**Design for Robotic Assembly Case Study.** Here, we show how TorchCAD's interference-along-a-path metric can be used to co-optimize assembly trajectories and component geometry when physical objectives and assemblability are in direct competition. Figure 15 shows the service hatch of a blended-wing-body UAV, and a robotic control sequence for installing a battery, an avionics module and two screws through this hatch. For aerodynamic and structural reasons, the airframe should be as thin and the hatch as small as possible, which conflicts with interference-free installation of the battery and avionics. We use an augmented Lagrangian [Hestenes 1969; Nocedal and Wright 2006] with Adam [Kingma and Ba 2015] to co-optimize these. Constraints are evaluated using `prog.evaluate_interferences()` as described in Section 6.

While we focus on robot arms here, swept interference can naturally also be checked for other tools or human hands, so we view this metric as a general assemblability check beyond robotic assembly.

Figure 15: Co-design of a service hatch and robotic assembly for a blended-wing-body UAV.

### 7.4 ML — Training with Online Geometry Checking

In previous work [Aebersold et al. 2027] we have shown that training directly on differentiable geometry checks is roughly 2–3 orders of magnitude more efficient than learning assembly constraints from data. However, in this previous study we used custom, application-specific geometry checking. TorchCAD now generalizes this to arbitrary geometries and provides an expanded set of checks. For example, TorchCAD can be used as follows. During training, a network predicts the parameters for a batch of designs:

`train.py`

```python
b_x, b_z = net(batch).split(1, dim=1)  # [B, 1]
design = prog.with_params(b_x=b_x, b_z=b_z)
```

All geometric checks are then evaluated for the whole batch:

`train.py`

```python
R = design.evaluate_constraints()
Q = design.evaluate_interferences()
```

with the residuals computed directly on GPU. Since these residuals are differentiable, they can then be used directly in a training loss:

`train.py`

```python
loss = R["b_on_a"].equalities.square().sum() + Q["b_clear"].inequalities.sum()
```

In our view, this will open up many exciting possibilities in ML for engineering.

## 8 Conclusion

In this paper, we present TorchCAD, a general, code-driven CSG CAD kernel. It offers **batched** (making it suitable to machine learning) and **differentiable** geometry checks, which run natively on GPU through PyTorch or a direct CUDA implementation. While it inherits the advantages of implicits (such as booleans that are unbreakable by construction and suitability for parallelization and automatic differentiation), it improves on previous implicit CAD kernels in some critical ways. **Referenceable faces and edges** allow for **differentiable face mates on implicit geometry** solely by evaluating intermediate states of the CSG tree. This enables, among other things, **gradient-based optimization of tolerance stack-ups** (case study in Section 7.1). Our mesh extraction provides not only sharp edges but also **meshes with labeled faces and edges**. Because it is derived statically from the CSG tree and measured with a continuous winning margin, **face referencing is (i) stable across topologies** and is therefore robust to large parameter changes as shown in the case study in Section 7.2, and (ii) **referenceable robustly in-code by LLMs since face and edge labels are derived statically from CSG structure.**

Overall, we see TorchCAD as a first step towards a family of CAD kernels that are a native part of modern autograd-based machine learning and optimization workflows.

### 8.1 Limitations

Of course, TorchCAD v0.1 is not without limitations.

**Compute.** In general, we have found that implicits can be compute intensive due to the high number of points being evaluated, especially in mesh extraction. The use of octrees and our CUDA implementation partially resolve this, although the latter incurs short compile times of up to a few seconds for complex assemblies when the structure of the CSG program $T$ is modified. Compute times could be improved further by *pruning the CSG tree itself* per region as done by Keeter [Keeter 2020] and Barbier et al. [2025]. Luckily, tree evaluations are highly parallel in most TorchCAD functionalities and will therefore benefit passively from likely future advances in GPUs. We intend to include more details about compute (and a comparison with B-rep) in a future version of this paper.

**Primitives and Capabilities.** Apart from smooth boolean blends, we do not yet support fillets or chamfers, especially on individual edges. Since these are critical to engineering design, we consider this a major limitation which many other implicit kernels share [Keeter 2024; LEAP 71 2024]. However, previous work has demonstrated restricting blends to a specific region by placing an additional “blend” solid [Pasko et al. 2005]. We suspect that our method for referencing and finding edges could provide a path forward on this issue (*e.g.*, by solving for the position of the blend solid), although it is unclear to us whether this would repeat the robustness issues common in B-rep.

General polygons and a 2D sketching tool are not yet implemented in TorchCAD, but these would be trivial to add.

**Edge and Face Finding.** The method for identifying faces and edges presented in Section 5 relies on having a high-quality base mesh. In particular, fine features can only be resolved if the underlying mesh does not undersample them as shown in Figure 16, so for parts with fine features we rely on high resolution in the initial sparse DMC extraction process. In the case of under-resolution, TorchCAD emits a warning which reports the affected region.

Figure 16: `prog.feature_mesh()` failures when the DMC base mesh is extracted at low grid resolution. Features thinner than a grid cell can be missed entirely (left) or be fragmented (right).

**Face Referencing and Mates.** Here, three major points remain. First, we currently only support face-to-face mates so far, with face-to-edge and edge-to-edge constraints still missing. Implementing these would involve evaluating the margins and transformed leaves of three (face-to-edge) or four (edge-to-edge) faces, respectively, and would be straightforward to implement.

Second, while TorchCAD naturally supports neural implicits, these are currently implemented as a single atomic primitive so that faces and edges cannot yet be identified. Supporting neural representations that model solids as fields of surface patches joined via CSG [Guo et al. 2022; Lin et al. 2025] would be a natural extension.

And, third, because face labels are derived from atomic leaves, disconnected faces of the same atomic, *e.g.*, a flat face split by a slot, share one label. This means that TorchCAD assigns *stable, but not necessarily unique, face and edge labels.*

**Differentiability.** First, TorchCAD is differentiable with respect to parameters $\boldsymbol{\theta}$ *given a parametrization and CSG tree structure $T$*. We cannot differentiate tree structure or parametrization (yet). Second, TorchCAD merely establishes that gradients are *well-defined* (including at hard booleans such as $\min$ by deterministically selecting a sub-/supergradient), not that they are *continuous* through hard booleans, across topology changes *etc.*

**Distance Field.** CSG operations on atomic SDFs do not preserve a true signed distance field [Marschner et al. 2023]. This can cause two types of issues. First, queries are susceptible to local extrema ($\star$ in Figure 17a) and $\nabla F$ is not the true descent direction toward $\{F=0\}$. We address this by avoiding global descent-based searches on the field as described in Sections 4 and 6 and by using conservative Lipschitz bounds. Second, level sets other than $\{F=0\}$ differ from those of a true SDF, which affects operations that offset the surface, as shown in Figures 17b and 17c. In the union of two solids that share a face (Figure 17d), $F$ is zero on that face. In this extreme case, any inward offset splits the solid in two.

Figure 17: CSG operations lead to inexact signed distance fields. Top: field $F$ from CSG. Bottom: exact SDF. (a) difference, with a local maximum of $F$ outside the solid ($\star$), (b) inward offset of a union, (c) outward offset of an intersection, (d) union of two solids that share a face.

**Human Usability.** TorchCAD geometry can currently only be created and edited via code, which we perceive as virtually unusable by humans. While we do provide a proto-GUI, it is at the moment mostly useful to view geometries and run some select commands. TorchCAD could certainly benefit from more intuitive ways to edit geometry such as visually aided primitive composition [nTop Inc. 2026] or bidirectional edits [Cascaval et al. 2022; Keeter 2024]. Of course, this is a more fundamental question about future human-AI interaction since CAD editing is rapidly being automated by LLMs.

### 8.2 Future Work

We are particularly excited about one more future direction. Current reinforcement learning for CAD code uses sparse, outcome-level rewards, such as IoU or Chamfer distance to a target shape [Kolodiazhnyi et al. 2026; Guan et al. 2025]. We suspect that the richer signal, *i.e.*, gradients with respect to the parameters $\boldsymbol{\theta}$, of a differentiable kernel like ours could help LLMs learn both the parameters and the structure of CAD programs better.

## Acknowledgements

We want to especially thank Timothée Peter (Prometheus) for the great discussions that led to some of the core insights around face and edge identification presented in this paper and Andrin Rehmann (Tufa Labs) for the discussions around differentiability in general. We also thank Millicent Schlafly (ETH Zürich) for the discussions and feedback surrounding robotic assembly.

This work was funded by the Swiss National Science Foundation (SNSF) under grant 2000-1-245867.

## References

- [Rossignac and Voelcker 1989] Jaroslaw R. Rossignac and Herbert B. Voelcker. 1989. Active Zones in CSG for Accelerating Boundary Evaluation, Redundancy Elimination, Interference Detection, and Shading Algorithms. ACM Transactions on Graphics 8, 1 (1989), 51-87. <https://doi.org/10.1145/49155.51123>
- [Guo et al. 2022] Hao-Xiang Guo, Yang Liu, Hao Pan, and Baining Guo. 2022. Implicit Conversion of Manifold B-Rep Solids by Neural Halfspace Representation. ACM Transactions on Graphics 41, 6 (2022), 276:1-276:15. <https://doi.org/10.1145/3550454.3555502>
- [Hoffmann and Rossignac 1996] Christoph M. Hoffmann and Jarek R. Rossignac. 1996. A Road Map to Solid Modeling. IEEE Transactions on Visualization and Computer Graphics 2, 1 (1996), 3-10. <https://doi.org/10.1109/2945.489381>
- [Siemens Digital Industries Software 2026d] Siemens Digital Industries Software. 2026d. Parasolid 3D Geometric Modeling. <https://www.siemens.com/en-us/products/plm-components/parasolid/>. Accessed 2026-12-09.
- [Spatial Corp. (Dassault Systèmes) 2026] Spatial Corp. (Dassault Systèmes). 2026. 3D ACIS Modeler. <https://www.spatial.com/products/3d-acis-modeling>. Accessed 2026-12-09.
- [CadQuery contributors 2026] CadQuery contributors. 2026. CadQuery. <https://doi.org/10.5281/zenodo.3955118> Concept DOI, all versions. Latest v2.8.0 (2026-06-20), version DOI 10.5281/zenodo.20777093.
- [Maitland 2026] Roger Maitland. 2026. build123d: A Python-based parametric CAD library. <https://doi.org/10.5281/zenodo.14872322> Concept DOI, all versions. Latest v0.13.0 (2026-09-21), version DOI 10.5281/zenodo.22882813.
- [Open Cascade SAS 2026] Open Cascade SAS. 2026. Open CASCADE Technology (OCCT). <https://occt3d.com/open-cascade-technology/index.html>. Version 8.0.2. Accessed 2026-12-09.
- [Rossignac and Requicha 1999] Jarek R. Rossignac and Aristides A. G. Requicha. 1999. Solid Modeling. In Wiley Encyclopedia of Electrical and Electronics Engineering, John G. Webster (Ed.). John Wiley & Sons. <https://doi.org/10.1002/047134608X.W7526>
- [Requicha 1983] Aristides A. G. Requicha. 1983. Toward a Theory of Geometric Tolerancing. The International Journal of Robotics Research 2, 4 (1983), 45-60. <https://doi.org/10.1177/027836498300200403>
- [Willis et al. 2022] Karl D. D. Willis, Pradeep Kumar Jayaraman, Hang Chu, Yunsheng Tian, Yifei Li, Daniele Grandi, Aditya Sanghi, Linh Tran, Joseph G. Lambourne, Armando Solar-Lezama, and Wojciech Matusik. 2022. JoinABLe: Learning Bottom-up Assembly of Parametric CAD Joints. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 15828-15839. <https://doi.org/10.1109/CVPR52688.2022.01539>
- [Shapiro 2002] Vadim Shapiro. 2002. Solid Modeling. In Handbook of Computer Aided Geometric Design, Gerald Farin, Josef Hoschek, and Myung-Soo Kim (Eds.). Elsevier, 473-518. <https://doi.org/10.1016/B978-044451104-1/50021-6>
- [Agarwal et al. 2018] Dheeraj Agarwal, Trevor T. Robinson, Cecil G. Armstrong, Simão Marques, Ilias Vasilopoulos, and Marcus Meyer. 2018. Parametric design velocity computation for CAD-based design optimization using adjoint methods. Engineering with Computers 34, 2 (2018), 225-239. <https://doi.org/10.1007/s00366-017-0534-x>
- [Haimes and Dannenhoffer 2013] Robert Haimes and John F. Dannenhoffer, III. 2013. The Engineering Sketch Pad: A Solid-Modeling, Feature-Based, Web-Enabled System for Building Parametric Geometry. In 21st AIAA Computational Fluid Dynamics Conference. <https://doi.org/10.2514/6.2013-3073> AIAA Paper 2013-3073.
- [Dannenhoffer and Haimes 2015] John F. Dannenhoffer, III and Robert Haimes. 2015. Design Sensitivity Calculations Directly on CAD-based Geometry. In 53rd AIAA Aerospace Sciences Meeting. <https://doi.org/10.2514/6.2015-1370> AIAA Paper 2015-1370.
- [Municipal Robotics 2026] Municipal Robotics. 2026. Exact Gradients Through a BRep Kernel. <https://muni.works/research/vcad>. Published 2026-11-13. Accessed 2026-12-17.
- [Cascaval et al. 2022] Dan Cascaval, Mira Shalah, Phillip Quinn, Rastislav Bodik, Maneesh Agrawala, and Adriana Schulz. 2022. Differentiable 3D CAD programs for bidirectional editing. Computer Graphics Forum 41, 2 (2022), 309-323. <https://doi.org/10.1111/cgf.14476>
- [Banović et al. 2018] Mladen Banović, Orest Mykhaskiv, Salvatore Auriemma, Andrea Walther, Herve Legrand, and Jens-Dominik Müller. 2018. Algorithmic Differentiation of the Open CASCADE Technology CAD Kernel and Its Coupling with an Adjoint CFD Solver. Optimization Methods and Software 33, 4-6 (2018), 813-828. <https://doi.org/10.1080/10556788.2018.1431235>
- [Banović et al. 2024] Mladen Banović, Thomas Hafemann, and Arthur Stück. 2024. Algorithmic Differentiation of the pythonOCC Geometric Modeling Library. In 9th European Congress on Computational Methods in Applied Sciences and Engineering (ECCOMAS Congress 2024). Lisbon, Portugal. <https://doi.org/10.23967/eccomas.2024.197>
- [Prasad et al. 2022] Anjana Deva Prasad, Aditya Balu, Harshil Shah, Soumik Sarkar, Chinmay Hegde, and Adarsh Krishnamurthy. 2022. NURBS-Diff: A Differentiable Programming Module for NURBS. Computer-Aided Design 146 (2022), 103199. <https://doi.org/10.1016/j.cad.2022.103199>
- [Siemens Digital Industries Software 2026b] Siemens Digital Industries Software. 2026b. D-Cubed 3D DCM. <https://www.siemens.com/en-gb/products/plm-components/d-cubed/3d-dcm/>. Accessed 2026-12-09.
- [Westhues and SolveSpace contributors 2026] Jonathan Westhues and SolveSpace contributors. 2026. SolveSpace: Parametric 2D/3D CAD. <https://solvespace.com>. Source: <https://github.com/solvespace/solvespace>. Accessed 2026-12-09.
- [Cascaval et al. 2023] Dan Cascaval, Rastislav Bodik, and Adriana Schulz. 2023. A Lineage-Based Referencing DSL for Computer-Aided Design. Proceedings of the ACM on Programming Languages 7, PLDI (2023), 76-99. <https://doi.org/10.1145/3591223>
- [Capoyleas et al. 1996] Vasilis Capoyleas, Xiangping Chen, and Christoph M. Hoffmann. 1996. Generic Naming in Generative, Constraint-Based Design. Computer-Aided Design 28, 1 (1996), 17-26. <https://doi.org/10.1016/0010-4485(95)00014-3>
- [Kripac 1997] Jiri Kripac. 1997. A Mechanism for Persistently Naming Topological Entities in History-Based Parametric Solid Models. Computer-Aided Design 29, 2 (1997), 113-122. <https://doi.org/10.1016/S0010-4485(96)00040-1>
- [Marcheix and Pierra 2002] David Marcheix and Guy Pierra. 2002. A Survey of the Persistent Naming Problem. In Proceedings of the Seventh ACM Symposium on Solid Modeling and Applications. 13-22. <https://doi.org/10.1145/566282.566288>
- [Marschner et al. 2023] Zoë Marschner, Silvia Sellán, Hsueh-Ti Derek Liu, and Alec Jacobson. 2023. Constructive Solid Geometry on Neural Signed Distance Fields. In SIGGRAPH Asia 2023 Conference Papers. <https://doi.org/10.1145/3610548.3618170>
- [Hart 1996] John C. Hart. 1996. Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces. The Visual Computer 12, 10 (1996), 527-545. <https://doi.org/10.1007/s003710050084>
- [Pasko and Adzhiev 2004] Alexander Pasko and Valery Adzhiev. 2004. Function-Based Shape Modeling: Mathematical Framework and Specialized Language. In Automated Deduction in Geometry (ADG 2002), Franz Winkler (Ed.). Lecture Notes in Computer Science, Vol. 2930. Springer, 132-160. <https://doi.org/10.1007/978-3-540-24616-9_9>
- [Osher and Sethian 1988] Stanley Osher and James A. Sethian. 1988. Fronts propagating with curvature-dependent speed: Algorithms based on Hamilton-Jacobi formulations. J. Comput. Phys. 79, 1 (1988), 12-49. <https://doi.org/10.1016/0021-9991(88)90002-2>
- [nTop Inc. 2026] nTop Inc. 2026. nTop 6.3 Release Notes. <https://docs.ntop.com/Product-Documentation/ntop/release-notes/version-6.3.md>. Accessed 2026-12-04.
- [Autodesk 2026] Autodesk. 2026. Fusion API: Volumetric Modeling, Advanced Topics. <https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/VolumetricAdvancedTopics_UM.htm>. Accessed 2026-12-04.
- [LEAP 71 2024] LEAP 71. 2024. PicoGK: A Compact Geometry Kernel for Computational Engineering. <https://github.com/leap71/PicoGK>. Accessed 2026-12-04.
- [Siemens Digital Industries Software 2026a] Siemens Digital Industries Software. 2026a. Advancing Additive #10: Implicit Modeling for Lattice-based Engineered Structures. <https://blogs.sw.siemens.com/additive/aa-e10/>. Accessed 2026-12-13.
- [Keeter 2020] Matthew J. Keeter. 2020. Massively parallel rendering of complex closed-form implicit surfaces. ACM Transactions on Graphics 39, 4, Article 141 (2020), 10 pages. <https://doi.org/10.1145/3386569.3392429>
- [Fayolle and Maltsev 2025] Pierre-Alain Fayolle and Evgenii Maltsev. 2025. PyFRep: Shape Modeling with Differentiable Function Representation. <https://doi.org/10.48550/arXiv.2504.14216> arXiv:2504.14216 [cs.GR]
- [Park et al. 2019] Jeong Joon Park, Peter R. Florence, Julian Straub, Richard A. Newcombe, and Steven Lovegrove. 2019. DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 165-174. <https://doi.org/10.1109/CVPR.2019.00025>
- [Mescheder et al. 2019] Lars Mescheder, Michael Oechsle, Michael Niemeyer, Sebastian Nowozin, and Andreas Geiger. 2019. Occupancy Networks: Learning 3D Reconstruction in Function Space. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 4455-4465. <https://doi.org/10.1109/CVPR.2019.00459>
- [Guo et al. 2014] Xu Guo, Weisheng Zhang, and Wenliang Zhong. 2014. Doing Topology Optimization Explicitly and Geometrically-A New Moving Morphable Components Based Framework. Journal of Applied Mechanics 81, 8 (2014), 081009. <https://doi.org/10.1115/1.4027609>
- [Wein et al. 2020] Fabian Wein, Peter D. Dunning, and Julián A. Norato. 2020. A review on feature-mapping methods for structural optimization. Structural and Multidisciplinary Optimization 62, 4 (2020), 1597-1638. <https://doi.org/10.1007/s00158-020-02649-6>
- [Padhy et al. 2025] Rahul Kumar Padhy, Pramod Thombre, Krishnan Suresh, and Aaditya Chandrasekhar. 2025. TreeTOp: Topology optimization using constructive solid geometry trees. Structural and Multidisciplinary Optimization 68, 2 (2025), 39. <https://doi.org/10.1007/s00158-025-03980-6>
- [Kania et al. 2020] Kacper Kania, Maciej Zięba, and Tomasz Kajdanowicz. 2020. UCSG-NET: Unsupervised Discovering of Constructive Solid Geometry Tree. In Advances in Neural Information Processing Systems, Vol. 33. Curran Associates, Inc., 8776-8786.
- [Yu et al. 2022] Fenggen Yu, Zhiqin Chen, Manyi Li, Aditya Sanghi, Hooman Shayani, Ali Mahdavi-Amiri, and Hao Zhang. 2022. CAPRI-Net: Learning Compact CAD Shapes with Adaptive Primitive Assembly. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 11758-11768. <https://doi.org/10.1109/CVPR52688.2022.01147>
- [Garifullin et al. 2026] Albert Garifullin, Nikolay Mayorov, Nikolay Petrov, Dmitrii Zhemchuzhnikov, Soslan Kabisov, and Vladimir Frolov. 2026. ICAD: Search-based Algorithm for CAD Reconstruction. <https://doi.org/10.48550/arXiv.2611.37246> arXiv:2611.37246 [cs.GR]
- [Vicini et al. 2022] Delio Vicini, Sébastien Speierer, and Wenzel Jakob. 2022. Differentiable Signed Distance Function Rendering. ACM Transactions on Graphics 41, 4 (2022), 125:1-125:18. <https://doi.org/10.1145/3528223.3530139>
- [Strecke and Stueckler 2021] Michael Strecke and Joerg Stueckler. 2021. DiffSDFSim: Differentiable Rigid-Body Dynamics With Implicit Shapes. In International Conference on 3D Vision (3DV). 96-105. <https://doi.org/10.1109/3DV53792.2021.00020>
- [Rehmann 2026] Andrin Rehmann. 2026. cadjoint: Differentiable Implicit CAD. <https://github.com/andrinr/cadjoint>. Commit 5925921, 2026-11-09. Accessed 2026-12-10.
- [Keeter 2024] Matthew Keeter. 2024. libfive: Infrastructure for Solid Modeling. <https://libfive.com>. Source: <https://github.com/libfive/libfive>. Accessed 2026-12-04.
- [Riso et al. 2024] Marzia Riso, Élie Michel, Axel Paris, Valentin Deschaintre, Mathieu Gaillard, and Fabio Pellacini. 2024. Direct Manipulation of Procedural Implicit Surfaces. ACM Transactions on Graphics 43, 6 (2024), 1-12. <https://doi.org/10.1145/3687936>
- [Quilez 2026] Inigo Quilez. 2026. Distance Functions. <https://iquilezles.org/articles/distfunctions/>. Accessed 2026-12-13.
- [Kolodiazhnyi et al. 2026] Maksim Kolodiazhnyi, Denis Tarasov, Dmitrii Zhemchuzhnikov, Alexander Nikulin, Ilya Zisman, Anna Vorontsova, Anton Konushin, Vladislav Kurenkov, and Danila Rukhovich. 2026. cadrille: Multi-modal CAD Reconstruction with Reinforcement Learning. In International Conference on Learning Representations (ICLR). <https://doi.org/10.48550/arXiv.2505.22914> arXiv:2505.22914 [cs.CV]
- [Rukhovich et al. 2025] Danila Rukhovich, Elona Dupont, Dimitrios Mallis, Kseniya Cherenkova, Anis Kacem, and Djamila Aouada. 2025. CAD-Recode: Reverse Engineering CAD Code From Point Clouds. In IEEE/CVF International Conference on Computer Vision (ICCV). 9801-9811. <https://doi.org/10.1109/ICCV51701.2025.00914>
- [Guan et al. 2025] Yandong Guan, Xilin Wang, Ximing Xing, Jing Zhang, Dong Xu, and Qian Yu. 2025. CAD-Coder: Text-to-CAD Generation with Chain-of-Thought and Geometric Reward. In Advances in Neural Information Processing Systems, Vol. 38. Curran Associates, Inc., 66550-66574. <https://doi.org/10.52202/085713-1999>
- [NVIDIA Corporation 2026] NVIDIA Corporation. 2026. USD BRep: Standalone C++ Library for Boundary Representation Solid Modeling. <https://github.com/NVIDIA-Omniverse/usd-brep> Version 1.0.2, Apache-2.0. Includes the SMLib geometry kernel.
- [OpenSCAD contributors 2026] OpenSCAD contributors. 2026. OpenSCAD: The Programmers Solid 3D CAD Modeller. <https://openscad.org/>. Source: <https://github.com/openscad/openscad>. Accessed 2026-12-17.
- [Onshape 2026] Onshape. 2026. Onshape API Documentation: Associativity. <https://onshape-public.github.io/docs/api-adv/associativity/>. Accessed 2026-12-17.
- [Siemens Digital Industries Software 2026c] Siemens Digital Industries Software. 2026c. NX Open Python API Reference, Designcenter 2606. Method FindObject. Siemens-shipped Python stubs, mirrored at <https://github.com/ugopen/nxopen_lib>. Accessed 2026-12-10.
- [Osher and Fedkiw 2003] Stanley Osher and Ronald Fedkiw. 2003. Level Set Methods and Dynamic Implicit Surfaces. Applied Mathematical Sciences, Vol. 153. Springer, New York. <https://doi.org/10.1007/b98879>
- [Quilez 2013] Inigo Quilez. 2013. Smooth Minimum. <https://iquilezles.org/articles/smin/>. Accessed 2026-12-13.
- [Keeter 2026] Matthew J. Keeter. 2026. Fidget: Blazing Fast Implicit Surface Evaluation. <https://github.com/mkeeter/fidget>. Accessed 2026-12-17.
- [Sullivan and Kaszynski 2019] C. Bane Sullivan and Alexander Kaszynski. 2019. PyVista: 3D Plotting and Mesh Analysis through a Streamlined Interface for the Visualization Toolkit (VTK). Journal of Open Source Software 4, 37 (2019), 1450. <https://doi.org/10.21105/joss.01450>
- [Lorensen and Cline 1987] William E. Lorensen and Harvey E. Cline. 1987. Marching Cubes: A High Resolution 3D Surface Construction Algorithm. ACM SIGGRAPH Computer Graphics 21, 4 (1987), 163-169. <https://doi.org/10.1145/37402.37422>
- [Nielson 2004] Gregory M. Nielson. 2004. Dual Marching Cubes. In IEEE Visualization 2004. 489-496. <https://doi.org/10.1109/VISUAL.2004.28>
- [Ju et al. 2002] Tao Ju, Frank Losasso, Scott Schaefer, and Joe Warren. 2002. Dual Contouring of Hermite Data. ACM Transactions on Graphics 21, 3 (2002), 339-346. <https://doi.org/10.1145/566654.566586>
- [Kobbelt et al. 2001] Leif P. Kobbelt, Mario Botsch, Ulrich Schwanecke, and Hans-Peter Seidel. 2001. Feature Sensitive Surface Extraction from Volume Data. In Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '01). 57-66. <https://doi.org/10.1145/383259.383265>
- [Remelli et al. 2020] Edoardo Remelli, Artem Lukoianov, Stephan R. Richter, Benoît Guillard, Timur Bagautdinov, Pierre Baque, and Pascal Fua. 2020. MeshSDF: Differentiable Iso-Surface Extraction. In Advances in Neural Information Processing Systems, Vol. 33. 22468-22478.
- [Shen et al. 2021] Tianchang Shen, Jun Gao, Kangxue Yin, Ming-Yu Liu, and Sanja Fidler. 2021. Deep Marching Tetrahedra: A Hybrid Representation for High-Resolution 3D Shape Synthesis. In Advances in Neural Information Processing Systems, Vol. 34.
- [Shen et al. 2023] Tianchang Shen, Jacob Munkberg, Jon Hasselgren, Kangxue Yin, Zian Wang, Wenzheng Chen, Zan Gojcic, Sanja Fidler, Nicholas Sharp, and Jun Gao. 2023. Flexible Isosurface Extraction for Gradient-Based Mesh Optimization. ACM Transactions on Graphics 42, 4 (2023). <https://doi.org/10.1145/3592430>
- [Binninger et al. 2025] Alexandre Binninger, Ruben Wiersma, Philipp Herholz, and Olga Sorkine-Hornung. 2025. TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization. ACM Transactions on Graphics 44, 4 (2025). <https://doi.org/10.1145/3730851>
- [Requicha and Voelcker 1985] Aristides A. G. Requicha and Herbert B. Voelcker. 1985. Boolean Operations in Solid Modeling: Boundary Evaluation and Merging Algorithms. Proc. IEEE 73, 1 (1985), 30-44. <https://doi.org/10.1109/PROC.1985.13108>
- [Du et al. 2022] Xingyi Du, Qingnan Zhou, Nathan Carr, and Tao Ju. 2022. Robust Computation of Implicit Surface Networks for Piecewise Linear Functions. ACM Transactions on Graphics 41, 4 (2022), 1-16. <https://doi.org/10.1145/3528223.3530176>
- [Ju et al. 2024] Yiwen Ju, Xingyi Du, Qingnan Zhou, Nathan Carr, and Tao Ju. 2024. Adaptive Grid Generation for Discretizing Implicit Complexes. ACM Transactions on Graphics 43, 4 (2024), 1-17. <https://doi.org/10.1145/3658215>
- [Labelle and Shewchuk 2007] François Labelle and Jonathan Richard Shewchuk. 2007. Isosurface Stuffing: Fast Tetrahedral Meshes with Good Dihedral Angles. ACM Transactions on Graphics 26, 3 (2007), 57. <https://doi.org/10.1145/1276377.1276448>
- [Botsch and Kobbelt 2004] Mario Botsch and Leif Kobbelt. 2004. A Remeshing Approach to Multiresolution Modeling. In Proceedings of the 2004 Eurographics/ACM SIGGRAPH Symposium on Geometry Processing. 185-192. <https://doi.org/10.1145/1057432.1057457>
- [Dyer et al. 2007] Ramsay Dyer, Hao Zhang, and Torsten Möller. 2007. Delaunay Mesh Construction. In Geometry Processing. The Eurographics Association, 273-282. <https://doi.org/10.2312/SGP/SGP07/273-282>
- [Botsch et al. 2010] Mario Botsch, Leif Kobbelt, Mark Pauly, Pierre Alliez, and Bruno Lévy. 2010. Polygon Mesh Processing. A K Peters/CRC Press. <https://doi.org/10.1201/b10688>
- [Hoppe et al. 1993] Hugues Hoppe, Tony DeRose, Tom Duchamp, John McDonald, and Werner Stuetzle. 1993. Mesh Optimization. In Proceedings of the 20th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '93). 19-26. <https://doi.org/10.1145/166117.166119>
- [Escobar et al. 2003] J. M. Escobar, E. Rodríguez, R. Montenegro, G. Montero, and J. M. González-Yuste. 2003. Simultaneous Untangling and Smoothing of Tetrahedral Meshes. Computer Methods in Applied Mechanics and Engineering 192, 25 (2003), 2775-2787. <https://doi.org/10.1016/S0045-7825(03)00299-8>
- [Garanzha et al. 2021] Vladimir Garanzha, Igor Kaporin, Liudmila Kudryavtseva, François Protais, Nicolas Ray, and Dmitry Sokolov. 2021. Foldover-free Maps in 50 Lines of Code. ACM Transactions on Graphics 40, 4 (2021), 1-16. <https://doi.org/10.1145/3450626.3459847>
- [Ratliff et al. 2009] Nathan Ratliff, Matt Zucker, J. Andrew Bagnell, and Siddhartha Srinivasa. 2009. CHOMP: Gradient Optimization Techniques for Efficient Motion Planning. In 2009 IEEE International Conference on Robotics and Automation. 489-494. <https://doi.org/10.1109/ROBOT.2009.5152817>
- [Zucker et al. 2013] Matt Zucker, Nathan Ratliff, Anca D. Dragan, Mihail Pivtoraiko, Matthew Klingensmith, Christopher M. Dellin, J. Andrew Bagnell, and Siddhartha S. Srinivasa. 2013. CHOMP: Covariant Hamiltonian Optimization for Motion Planning. The International Journal of Robotics Research 32, 9-10 (2013), 1164-1193. <https://doi.org/10.1177/0278364913488805>
- [Dunn et al. 2024] Ryan C. Dunn, Anugrah Jo Joshy, Jui-Te Lin, Cédric Girerd, Tania K. Morimoto, and John T. Hwang. 2024. Scalable Enforcement of Geometric Non-interference Constraints for Gradient-Based Optimization. Optimization and Engineering 25, 4 (2024), 1849-1882. <https://doi.org/10.1007/s11081-023-09864-2>
- [Fletcher et al. 2026] Andrew H. Fletcher, Hollis A. Smith, and John T. Hwang. 2026. Efficient and Robust Enforcement of Geometric Non-interference Constraints for Large-Scale Multidisciplinary Design Optimization. In AIAA AVIATION 2026 Forum. <https://doi.org/10.2514/6.2026-4501>
- [Macklin et al. 2020] Miles Macklin, Kenny Erleben, Matthias Müller, Nuttapong Chentanez, Stefan Jeschke, and Zach Corse. 2020. Local Optimization for Robust Signed Distance Field Collision. Proceedings of the ACM on Computer Graphics and Interactive Techniques 3, 1 (2020), 1-17. <https://doi.org/10.1145/3384538>
- [Hong and Chang 2002] Y. S. Hong and T.-C. Chang. 2002. A comprehensive review of tolerancing research. International Journal of Production Research 40, 11 (2002), 2425-2459. <https://doi.org/10.1080/00207540210128242>
- [Chase and Parkinson 1991] Kenneth W. Chase and Alan R. Parkinson. 1991. A survey of research in the application of tolerance analysis to the design of mechanical assemblies. Research in Engineering Design 3, 1 (1991), 23-37. <https://doi.org/10.1007/BF01580066>
- [Evans 1975] D. H. Evans. 1975. Statistical tolerancing: The state of the art, Part II. Methods for estimating moments. Journal of Quality Technology 7, 1 (1975), 1-12. <https://doi.org/10.1080/00224065.1975.11980657>
- [Hasofer and Lind 1974] Abraham M. Hasofer and Niels C. Lind. 1974. Exact and invariant second-moment code format. Journal of the Engineering Mechanics Division 100, 1 (1974), 111-121. <https://doi.org/10.1061/JMCEA3.0001848>
- [Dimensional Control Systems 2026] Dimensional Control Systems. 2026. 3DCS Variation Analyst. <https://www.3dcs.com/>. Tolerance analysis software. Accessed 2026-12-17.
- [Siemens Digital Industries Software 2026e] Siemens Digital Industries Software. 2026e. Tecnomatix Variation Analysis (formerly VSA). <https://resources.sw.siemens.com/en-US/fact-sheet-predict-and-reduce-the-impact-of-variation-on-product-dimensional-quality>. Fact sheet. Accessed 2026-12-17.
- [Lee and Johnson 1993] J. Lee and G. E. Johnson. 1993. Optimal Tolerance Allotment Using a Genetic Algorithm and Truncated Monte Carlo Simulation. Computer-Aided Design 25, 9 (1993), 601-611. <https://doi.org/10.1016/0010-4485(93)90075-Y>
- [Hallmann et al. 2020] Martin Hallmann, Benjamin Schleich, and Sandro Wartzack. 2020. From Tolerance Allocation to Tolerance-Cost Optimization: A Comprehensive Literature Review. The International Journal of Advanced Manufacturing Technology 107, 11-12 (2020), 4859-4912. <https://doi.org/10.1007/s00170-020-05254-5>
- [Roth et al. 2024] Martin Roth, Stephan Freitag, Michael Franz, Stefan Goetz, and Sandro Wartzack. 2024. Accelerating Sampling-Based Tolerance-Cost Optimization by Adaptive Surrogate Models. Engineering Optimization 57, 2 (2024), 404-426. <https://doi.org/10.1080/0305215X.2024.2306142>
- [Pennecot et al. 2014] Gaetan Pennecot, Pierre-Yves Droz, Drew Eugene Ulrich, Daniel Gruver, Zachary Morriss, and Anthony Levandowski. 2014. Devices and Methods for a Rotating LIDAR Platform with a Shared Transmit/Receive Path. US Patent 8,836,922 B1. <https://patents.google.com/patent/US8836922B1> Assignee Google Inc. Filed 2013-08-20, issued 2014-09-16.
- [Cai et al. 1996] W. Cai, S. J. Hu, and J. X. Yuan. 1996. Deformable Sheet Metal Fixturing: Principles, Algorithms, and Simulations. Journal of Manufacturing Science and Engineering 118, 3 (1996), 318-324. <https://doi.org/10.1115/1.2831031>
- [Levenberg 1944] Kenneth Levenberg. 1944. A Method for the Solution of Certain Non-Linear Problems in Least Squares. Quart. Appl. Math. 2, 2 (1944), 164-168. <https://doi.org/10.1090/qam/10666>
- [Marquardt 1963] Donald W. Marquardt. 1963. An Algorithm for Least-Squares Estimation of Nonlinear Parameters. J. Soc. Indust. Appl. Math. 11, 2 (1963), 431-441. <https://doi.org/10.1137/0111030>
- [Krantz and Parks 2013] Steven G. Krantz and Harold R. Parks. 2013. The Implicit Function Theorem: History, Theory, and Applications. Birkhäuser, New York. <https://doi.org/10.1007/978-1-4614-5981-1>
- [Glynn 1990] Peter W. Glynn. 1990. Likelihood Ratio Gradient Estimation for Stochastic Systems. Commun. ACM 33, 10 (1990), 75-84. <https://doi.org/10.1145/84537.84552>
- [Kleijnen and Rubinstein 1996] Jack P. C. Kleijnen and Reuven Y. Rubinstein. 1996. Optimization and Sensitivity Analysis of Computer Simulation Models by the Score Function Method. European Journal of Operational Research 88, 3 (1996), 413-427. <https://doi.org/10.1016/0377-2217(95)00107-7>
- [Mohamed et al. 2020] Shakir Mohamed, Mihaela Rosca, Michael Figurnov, and Andriy Mnih. 2020. Monte Carlo Gradient Estimation in Machine Learning. Journal of Machine Learning Research 21, 132 (2020), 1-62.
- [Svanberg 1987] Krister Svanberg. 1987. The Method of Moving Asymptotes-a New Method for Structural Optimization. Internat. J. Numer. Methods Engrg. 24, 2 (1987), 359-373. <https://doi.org/10.1002/nme.1620240207>
- [Pironneau 1974] Olivier Pironneau. 1974. On Optimum Design in Fluid Mechanics. Journal of Fluid Mechanics 64, 1 (1974), 97-110. <https://doi.org/10.1017/S0022112074002023>
- [Jameson 1988] Antony Jameson. 1988. Aerodynamic Design via Control Theory. Journal of Scientific Computing 3, 3 (1988), 233-260. <https://doi.org/10.1007/BF01061285>
- [Giles and Pierce 2000] Michael B. Giles and Niles A. Pierce. 2000. An Introduction to the Adjoint Approach to Design. Flow, Turbulence and Combustion 65, 3-4 (2000), 393-415. <https://doi.org/10.1023/A:1011430410075>
- [Paszke et al. 2019] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. 2019. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In Advances in Neural Information Processing Systems, Vol. 32. Curran Associates, Inc. <https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html>
- [Bradbury et al. 2018] James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. 2018. JAX: Composable Transformations of Python+NumPy Programs. <https://github.com/jax-ml/jax>.
- [Bezgin et al. 2023] Deniz A. Bezgin, Aaron B. Buhendwa, and Nikolaus A. Adams. 2023. JAX-Fluids: A Fully-Differentiable High-Order Computational Fluid Dynamics Solver for Compressible Two-Phase Flows. Computer Physics Communications 282 (2023), 108527. <https://doi.org/10.1016/j.cpc.2022.108527>
- [Meyer 2025] Nils Meyer. 2025. torch-fem: GPU-Accelerated Differentiable Finite Elements in PyTorch. <https://doi.org/10.5281/zenodo.20306384>
- [Xue et al. 2023] Tianju Xue, Shuheng Liao, Zhengtao Gan, Chanwook Park, Xiaoyu Xie, Wing Kam Liu, and Jian Cao. 2023. JAX-FEM: A Differentiable GPU-Accelerated 3D Finite Element Solver for Automatic Inverse Design and Mechanistic Data Science. Computer Physics Communications 291 (2023), 108802. <https://doi.org/10.1016/j.cpc.2023.108802>
- [Farrell et al. 2013] Patrick E. Farrell, David A. Ham, Simon W. Funke, and Marie E. Rognes. 2013. Automated Derivation of the Adjoint of High-Level Transient Finite Element Programs. SIAM Journal on Scientific Computing 35, 4 (2013), C369-C393. <https://doi.org/10.1137/120873558>
- [Robinson et al. 2012] Trevor T. Robinson, Cecil G. Armstrong, Hung Soon Chua, Carsten Othmer, and Thorsten Grahs. 2012. Optimizing Parameterized CAD Geometries Using Sensitivities Based on Adjoint Functions. Computer-Aided Design and Applications 9, 3 (2012), 253-268. <https://doi.org/10.3722/cadaps.2012.253-268>
- [Bendsøe and Sigmund 2003] Martin P. Bendsøe and Ole Sigmund. 2003. Topology Optimization: Theory, Methods, and Applications. Springer. <https://doi.org/10.1007/978-3-662-05086-6>
- [Allaire et al. 2004] Grégoire Allaire, François Jouve, and Anca-Maria Toader. 2004. Structural Optimization Using Sensitivity Analysis and a Level-Set Method. J. Comput. Phys. 194, 1 (2004), 363-393. <https://doi.org/10.1016/j.jcp.2003.09.032>
- [Wang et al. 2003] Michael Yu Wang, Xiaoming Wang, and Dongming Guo. 2003. A Level Set Method for Structural Topology Optimization. Computer Methods in Applied Mechanics and Engineering 192, 1-2 (2003), 227-246. <https://doi.org/10.1016/S0045-7825(02)00559-5>
- [Sigmund 2001] Ole Sigmund. 2001. A 99 Line Topology Optimization Code Written in Matlab. Structural and Multidisciplinary Optimization 21, 2 (2001), 120-127. <https://doi.org/10.1007/s001580050176>
- [Hele-Shaw 1898] Henry S. Hele-Shaw. 1898. The Flow of Water. Nature 58, 1489 (1898), 34-36. <https://doi.org/10.1038/058034a0>
- [Sawhney et al. 2023] Rohan Sawhney, Bailey Miller, Ioannis Gkioulekas, and Keenan Crane. 2023. Walk on Stars: A Grid-Free Monte Carlo Method for PDEs with Neumann Boundary Conditions. ACM Transactions on Graphics 42, 4 (2023). <https://doi.org/10.1145/3592398>
- [Miller et al. 2024] Bailey Miller, Rohan Sawhney, Keenan Crane, and Ioannis Gkioulekas. 2024. Differential Walk on Spheres. ACM Transactions on Graphics 43, 6 (2024). <https://doi.org/10.1145/3687913>
- [Allison and Herber 2014] James T. Allison and Daniel R. Herber. 2014. Multidisciplinary Design Optimization of Dynamic Engineering Systems. AIAA Journal 52, 4 (2014), 691-710. <https://doi.org/10.2514/1.J052182>
- [Ha et al. 2018] Sehoon Ha, Stelian Coros, Alexander Alspach, Joohyung Kim, and Katsu Yamane. 2018. Computational Co-Optimization of Design Parameters and Motion Trajectories for Robotic Systems. The International Journal of Robotics Research 37, 13-14 (2018), 1521-1536. <https://doi.org/10.1177/0278364918771172>
- [Xu et al. 2021] Jie Xu, Tao Chen, Lara Zlokapa, Michael Foshey, Wojciech Matusik, Shinjiro Sueda, and Pulkit Agrawal. 2021. An End-to-End Differentiable Framework for Contact-Aware Robot Design. In Robotics: Science and Systems (RSS). <https://doi.org/10.15607/RSS.2021.XVII.008>
- [Tozoni et al. 2021] Davi Colli Tozoni, YunFan Zhou, and Denis Zorin. 2021. Optimizing contact-based assemblies. ACM Transactions on Graphics 40, 6 (2021), 269:1-269:19. <https://doi.org/10.1145/3478513.3480552>
- [Morris and Behandish 2022] Clinton B. Morris and Morad Behandish. 2022. Co-generation of Collision-Free Shapes for Arbitrary One-Parametric Motion. Computer-Aided Design 151 (2022), 103323. <https://doi.org/10.1016/j.cad.2022.103323>
- [Tian et al. 2024] Yunsheng Tian, Karl D. D. Willis, Bassel Al Omari, Jieliang Luo, Pingchuan Ma, Yichen Li, Farhad Javid, Edward Gu, Joshua Jacob, Shinjiro Sueda, Hui Li, Sachin Chitta, and Wojciech Matusik. 2024. ASAP: Automated Sequence Planning for Complex Robotic Assembly with Physical Feasibility. In IEEE International Conference on Robotics and Automation (ICRA). 4380-4386. <https://doi.org/10.1109/ICRA57147.2024.10611595>
- [Tian et al. 2025] Yunsheng Tian, Joshua Jacob, Yijiang Huang, Jialiang Zhao, Edward Li Gu, Pingchuan Ma, Annan Zhang, Farhad Javid, Branden Romero, Sachin Chitta, Shinjiro Sueda, Hui Li, and Wojciech Matusik. 2025. Fabrica: Dual-Arm Assembly of General Multi-Part Objects via Integrated Planning and Learning. In Proceedings of The 9th Conference on Robot Learning (CoRL) (Proceedings of Machine Learning Research, Vol. 305). 406-419.
- [Freeman et al. 2021] C. Daniel Freeman, Erik Frey, Anton Raichuk, Sertan Girgin, Igor Mordatch, and Olivier Bachem. 2021. Brax: A Differentiable Physics Engine for Large Scale Rigid Body Simulation. In Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks, Vol. 1. <https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/d1f491a404d6854880943e5c3cd9ca25-Abstract-round1.html>
- [Google DeepMind 2026] Google DeepMind. 2026. MuJoCo XLA (MJX). <https://mujoco.readthedocs.io/en/stable/mjx.html>. Accessed 2026-12-17.
- [Werling et al. 2021] Keenon Werling, Dalton Omens, Jeongseok Lee, Ioannis Exarchos, and C. Karen Liu. 2021. Fast and Feature-Complete Differentiable Physics Engine for Articulated Rigid Bodies with Contact Constraints. In Robotics: Science and Systems (RSS). <https://doi.org/10.15607/RSS.2021.XVII.034>
- [Schlafly et al. 2026] Millicent Schlafly, Fabio Schaub, Diogo Costa Pais, Luca Lelli, Janne Dvorak, Claire Colmont, Sven Marti, and Mark D. Fuge. 2026. On-Demand Robotic Assembly via Differentiable Geometric Part Repair. <https://doi.org/10.48550/arXiv.2610.09777> arXiv:2610.09777 [cs.RO]
- [Hestenes 1969] Magnus R. Hestenes. 1969. Multiplier and Gradient Methods. Journal of Optimization Theory and Applications 4, 5 (1969), 303-320. <https://doi.org/10.1007/BF00927673>
- [Nocedal and Wright 2006] Jorge Nocedal and Stephen J. Wright. 2006. Numerical Optimization (2 ed.). Springer, New York. <https://doi.org/10.1007/978-0-387-40065-5>
- [Kingma and Ba 2015] Diederik P. Kingma and Jimmy Ba. 2015. Adam: A Method for Stochastic Optimization. In International Conference on Learning Representations (ICLR). arXiv:1412.6980
- [Aebersold et al. 2027] Tim Aebersold, Soheyl Massoudi, and Mark D. Fuge. 2027. GLUE: Coordinating Pre-Trained Generative Models for System-Level Design. Computer-Aided Design 203 (2027), 104185. <https://doi.org/10.1016/j.cad.2026.104185>
- [Barbier et al. 2025] Wilhem Barbier, Mathieu Sanchez, Axel Paris, Élie Michel, Thibaud Lambert, Tamy Boubekeur, Mathias Paulin, and Theo Thonat. 2025. Lipschitz Pruning: Hierarchical Simplification of Primitive-Based SDFs. Computer Graphics Forum 44, 2 (2025), e70057. <https://doi.org/10.1111/cgf.70057>
- [Pasko et al. 2005] Galina I. Pasko, Alexander A. Pasko, and Tosiyasu L. Kunii. 2005. Bounded Blending for Function-Based Shape Modeling. IEEE Computer Graphics and Applications 25, 2 (2005), 36-45. <https://doi.org/10.1109/MCG.2005.37>
- [Lin et al. 2025] Guying Lin, Lei Yang, Congyi Zhang, Hao Pan, Yuhan Ping, Guodong Wei, Taku Komura, John Keyser, and Wenping Wang. 2025. Patch-Grid: An Efficient and Feature-Preserving Neural Implicit Surface Representation. ACM Transactions on Graphics 44, 2 (2025), 1-21. <https://doi.org/10.1145/3727142>

## A Notation

| Group | Symbol | Meaning |
|---|---|---|
| Geometry | $\mathbf{x} \in \mathbb{R}^3$ | Spatial query point |
| Geometry | $\boldsymbol{\theta} \in \mathbb{R}^p$ | Design parameters |
| Geometry | $T$ | Program (CSG tree) of a solid |
| Geometry | $F(\mathbf{x}, \boldsymbol{\theta})$ | Field of the solid |
| Geometry | $S = \{F \le 0\}$ | Solid, with surface $\{F = 0\}$ |
| Geometry | $X$, $\Theta$ | Batches of $N$ queries and $B$ parameter vectors |
| Tree | $u, v, w$, $\mathcal{C}_v$ | Nodes of the tree, children of node $v$ |
| Tree | $f_v$, $\phi_v$ | Field at node $v$, atomic field of leaf $v$ |
| Tree | $\Pi$ | Boolean (min, max, smooth variants) |
| Tree | $\psi$ | Transform of a single child |
| Tree | $\Psi_v$ | Composed transform of leaf $v$ |
| Tree | $\mathcal{V}$ | Set of nodes whose fields $T$ returns |
| Attribution | $v^*(\mathbf{x})$, $m_v(\mathbf{x}, \boldsymbol{\theta})$ | Active leaf at $\mathbf{x}$, winning margin of leaf $v$ |
| Attribution | $c$, $c'$ | Child of $\Pi$ on the path of $v$, and its sibling |
| Attribution | $\operatorname{sgn}(\Pi)$ | $+1$ for min, $-1$ for max |
| Attribution | $r_\Pi$ | Blend radius of a smooth boolean |
| Attribution | $\Gamma_v$, $E_{vw}$ | Face of leaf $v$, edge between leaves $v$ and $w$ |
| Constraints | $\mathcal{X}_v$ | Point set on the face of leaf $v$ |
| Constraints | $\bar{\mathbf{x}}_v$, $\mathbf{x}_v^*$ | Mean of $\mathcal{X}_v$, closest-pair point |
| Constraints | $R_{vw}$, $M_{vw}$ | Constraint residual, exposure |
| Constraints | $\mathbf{n}_v$, $\mathbf{a}_v$ | Normal and axis of leaf $v$ |
| Meshing | $\mathbf{p}_i$, $\mathbf{c}_k$ | Mesh vertex $i$, centroid of mesh element $k$ |
| Meshing | $\mathbf{p}_{vw}$, $\mathbf{p}_{uvw}$ | New vertex on edge $E_{vw}$, on a corner |
| Meshing | $\mathcal{N}(i)$ | Elements adjacent to vertex $i$ |
| Interference | $F_A$, $F_B$ | Fields of the solids $A$ and $B$ |
| Interference | $\Omega$ | Search domain |
| Interference | $s$ | Final cell width of the octree |
| Interference | $L$ | Lipschitz bound |
| Interference | $\mathbf{x}_C$, $r_C$ | Center and half-diagonal of cell $C$ |
| Interference | $V_{AB}$, $D_{AB}$, $Q_{AB}$ | Integral term, deepest depth, combined metric |

Table 2: Notation.

## Notes

[^1]: After CSG operations such as min and max, $F$ is in general no longer the exact distance but only a bound on it [Marschner et al. 2023; Hart 1996]. We approach this issue by using conservative Lipschitz bounds in meshing and constraint evaluation.
[^2]: Note: there are some cases where the atomic and the primitive are equivalent, *e.g.*, a sphere or Bézier surface.
[^3]: If $\Pi_\text{Inverse} : f_v = -f_c$ or $\Pi_\text{Subtract} : f_v = \max(f_c, -f_{c'})$ are used, this can also be negative: $F(\mathbf{x}, \boldsymbol{\theta}) = \, -\phi_{v^*}(\Psi_{v^*}^{-1}\mathbf{x}, \boldsymbol{\theta})$.
[^4]: In a difference, the subtracted sibling enters as $-f_{c'}$. For booleans with >2 inputs (*e.g.*, union of three bodies), $\Pi$ first combines all other children into one sibling $f_{c'}$.
[^5]: In the figure, we neglect that $f_2$ (box) itself consists of a boolean over atomics (halfspaces, one for each face), and we don’t show the edges between these faces.
[^6]: Similarly, `prog.volume_mesh()` returns a tetrahedral mesh for finite element analysis using isosurface stuffing [Labelle and Shewchuk 2007].
[^7]: This system implicitly also solves for $\phi_w(\Psi_w^{-1}\mathbf{p}) = 0$ since this falls automatically out of $\phi_v(\Psi_v^{-1}\mathbf{p}) = 0$ when $m_v(\mathbf{p}) = m_w(\mathbf{p})$ is satisfied. Including all three equations would result in a redundant system. We choose to include $m_v(\mathbf{p}) - m_w(\mathbf{p}) = 0$ instead of a second leaf term because it can be used natively with blends (smooth union).
[^8]: To avoid channels narrower than mesh resolution, any channel width $w_i < 2$ mm is closed in the optimizer update.

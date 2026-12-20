---
publish: true
title: "논문 완전 해설: Don't Play Favorites (Minority Guidance)"
description: "Soobin Um, Suhyeon Lee, Jong Chul Ye (KAIST, ICLR 2024) — Tweedie 복원 편향, Minority Score, Minority Guidance 완전 정리"
date: 2026-12-20
tags:
  - paper
  - diffusion
  - minority-generation
  - iclr-2024
venue: ICLR 2024
year: 2024
url: https://arxiv.org/abs/2301.12334
code_url: https://github.com/soobin-um/minority-guidance
---

상위: [[study/ml-papers/index|ML / AI 논문]] · [[study/index|학습 메인]]

> **원문 정보**: Soobin Um, Suhyeon Lee, Jong Chul Ye (KAIST) · *Published as a conference paper at ICLR 2024*  
> **링크**: [arXiv:2301.12334](https://arxiv.org/abs/2301.12334) · [공식 GitHub 코드](https://github.com/soobin-um/minority-guidance)  
> *이 글의 모든 그림과 핵심 수치는 공식 ICLR 2024 PDF 원문에서 직접 발췌·대조 검증했습니다.*

---

## 1. 논문이 해결하려는 핵심 문제

일반적인 Diffusion Model은 학습 데이터의 전체 분포를 학습하기 때문에, **밀도가 높은 일반적인 샘플(Majority)**을 주로 생성하고 **밀도가 낮은 독특한 특징의 샘플(Minority)**은 충분히 생성하지 못하는 **Majority-oriented Generation** 경향을 보입니다.

| 개념 | 의미 | 예시 (얼굴 데이터셋 CelebA) |
|---|---|---|
| **Majority samples** | 데이터 분포에서 밀도가 높은 샘플 (high likelihood) | 흔한 정면 얼굴 |
| **Minority samples** | 데이터 분포에서 밀도가 낮은 영역의 독특한 샘플 (low likelihood) | 안경, 모자, 특이한 외형 등 |

> **핵심 구분**: Minority는 단순히 "개수가 적은 클래스"만이 아니라 **데이터 분포상 저밀도 영역에 놓인 독특한 특징의 샘플**을 뜻합니다. 따라서 고정된 속성이 아니라 **데이터 분포에 따라 결정**됩니다.

### 왜 중요한가?
1. **Medical Imaging**: 정상 뇌 MRI보다 훨씬 적은 **희귀 병변·심각한 뇌 위축** 영상을 생성해 데이터 증강에 활용 가능.
2. **Fairness**: 학습 데이터에서 덜 대표되는 소수 특징 생성을 늘려 편향 완화.
3. **Creative AI**: 전형적이지 않은 독창적·희귀한 시각 특징 생성.

---

## 2. 핵심 아이디어 한눈에 보기

> **"기존 Diffusion Model이 어떤 이미지가 일반적인지 학습했다면, 그 모델의 복원 능력을 이용해 어떤 이미지가 독특한지도 측정할 수 있지 않을까?"**

```mermaid
flowchart LR
    A["1. Pretrained DDPM"] --> B["2. Noise 추가 (x_t) &<br/>Tweedie 복원 (x̂_0)"]
    B --> C["3. Minority Score<br/>d(x_0, x̂_0) (LPIPS)"]
    C --> D["4. Quantile 분류<br/>l̃ ∈ {0..L-1}"]
    D --> E["5. Minority Classifier<br/>p_ψ(l̃ | x_t, t) 학습"]
    E --> F["6. Minority Guidance<br/>s* + w∇log p_ψ(l̃|x_t)"]
    F --> G["7. Minority Sample 생성"]
```

---

## 3. Diffusion Model 수학적 원리 (DDPM)

### 3.1 Forward Process (노이즈 추가)

원본 이미지 $x_0 \sim q(x_0)$ 에 Gaussian Noise를 점진적으로 추가합니다.

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\, \sqrt{1-\beta_t} x_{t-1},\, \beta_t I\right)
$$

$\alpha_t = \prod_{s=1}^{t}(1-\beta_s)$ 로 정의하면, 중간 단계를 거치지 않고 임의 시점 $t$ 의 노이즈 이미지를 한 번에 샘플링할 수 있습니다 (**Eq. (1)**).

$$
q_{\alpha_t}(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\, \sqrt{\alpha_t} x_0,\, (1-\alpha_t) I\right) \tag{1}
$$

$$
x_t = \sqrt{\alpha_t} x_0 + \sqrt{1-\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

### 3.2 Reverse Process & Score Function

Reverse Process는 학습된 Score Network $s_\theta(x_t, t) \approx \nabla_{x_t}\log q_{\alpha_t}(x_t)$ 를 이용해 확률밀도가 높아지는 방향으로 노이즈를 제거합니다 (**Eq. (3)**).

$$
x_{t-1} = \frac{1}{\sqrt{1-\beta_t}}\left(x_t + \beta_t s_\theta(x_t, t)\right) + \sqrt{\beta_t}\,z, \qquad z \sim \mathcal{N}(0, I) \tag{3}
$$

Score Network는 **Denoising Score Matching(DSM)** 목적함수로 학습됩니다 (**Eq. (2)**).

$$
\min_\theta \sum_{t=1}^{T} w_t\, \mathbb{E}_{q(x_0)q_{\alpha_t}(x_t \mid x_0)}\left[\left\|s_\theta(x_t, t) - \nabla_{x_t}\log q_{\alpha_t}(x_t \mid x_0)\right\|_2^2\right] \tag{2}
$$

---

## 4. Tweedie's Formula와 Majority Bias

### 4.1 Tweedie's Formula (원본 사후평균 복원)

노이즈가 섞인 관측값 $x_t$ 와 Score Function만으로 원본 이미지의 **사후평균(Posterior Mean)** 을 한 번에 복원할 수 있습니다 (**Eq. (4)**, **Eq. (6)**).

$$
\mathbb{E}[x_0 \mid x_t] = \frac{1}{\sqrt{\alpha_t}}\left(x_t + (1-\alpha_t)\nabla_{x_t}\log q_{\alpha_t}(x_t)\right) \tag{4}
$$

$$
\hat{x}_0 = \frac{1}{\sqrt{\alpha_t}}\left(x_t + (1-\alpha_t)s_\theta^*(x_t, t)\right) \tag{6}
$$

### 4.2 왜 Majority Bias가 생기는가? (Proposition 1)

논문 **Proposition 1**은 최적 Score가 단일 원본이 아니라 **$x_t$ 에 대응 가능한 모든 원본들의 조건부 평균 Score**임을 보입니다.

$$
s_\theta^*(x_t, t) = \mathbb{E}_{q_{\alpha_t}(x_0 \mid x_t)}\left[\nabla_{x_t}\log q_{\alpha_t}(x_t \mid x_0)\right]
$$

강한 노이즈($t = 0.9T$)를 주면 원래 특징이 흐려지고, 사후평균은 데이터셋에서 훨씬 많이 등장하는 **Majority 특징 쪽으로 끌려갑니다.**

![Figure 1: Inherent bias of Tweedie-based denoiser toward majority features](../../assets/minority-guidance/fig1_majority_bias.png)
*출처: Um et al. (ICLR 2024), **Figure 1** (p.2). (a) CelebA에서 $t=0.9T$ 노이즈 추가 후 Tweedie 복원(`Eq. (6)`): 위쪽 Majority는 주요 특징이 잘 복원되지만, 아래쪽 Minority(모자·헬멧·측면 얼굴 등)는 독특한 특징이 사라지고 평범한 얼굴로 복원됨. (b) 최적 Score의 기하학적 직관.*

---

## 5. Minority Score: 독특함 측정 지표

앞선 복원 편향을 역으로 이용해, **원본과 Tweedie 복원 결과의 차이**로 독특함을 수치화합니다 (**Eq. (7)**).

$$
l(x_0; s_\theta^*) = \mathbb{E}_{q_{\alpha_t}(x_t \mid x_0)}\left[d(x_0, \hat{x}_0)\right] \tag{7}
$$

- **Majority Sample**: 주요 특징이 잘 복원됨 → $d(x_0, \hat{x}_0)$ **낮음**
- **Minority Sample**: 독특한 특징이 손실됨 → $d(x_0, \hat{x}_0)$ **높음**

![Figure 2: Real samples across smallest, moderate, and highest minority scores](../../assets/minority-guidance/fig2_minority_score_samples.png)
*출처: Um et al. (ICLR 2024), **Figure 2** (p.5). CelebA · CIFAR-10 · LSUN에서 Minority Score가 가장 작은 샘플(왼쪽)부터 가장 큰 샘플(오른쪽)까지 정렬한 결과. 오른쪽으로 갈수록 모자·헬멧·강한 변장·복잡한 침실 등 독특한 샘플이 모임.*

### 5.1 왜 LPIPS를 쓰는가?
부록 D.1(Figure 9, Table 3, p.22)에서 `L1` / `L2` / `LPIPS`를 비교한 결과, **`L1`과 `L2`는 단순히 밝기나 채도가 높은 이미지에도 높은 점수를 부여**하는 오작동을 보였습니다. **`LPIPS`**는 이러한 비의미적 변화에 덜 민감하므로 모든 주 실험의 거리 함수 $d(\cdot, \cdot)$ 로 채택되었습니다.

### 5.2 Corollary 1: Noise Prediction Error와의 관계
$s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1-\alpha_t}}$ 관계를 대입하면 **L2 거리일 때** Minority Score는 Noise Prediction Error에 비례합니다.

$$
l(x_0; s_\theta^*) = \frac{1-\alpha_t}{\alpha_t}\,\mathbb{E}_{\epsilon}\!\left[\|\epsilon_\theta^*(x_t, t) - \epsilon\|_2^2\right]
$$

> *주의*: 이 등가 관계는 **L2 Distance**에서만 정확히 성립합니다. 실험에서 쓰는 LPIPS Minority Score와 Noise Prediction Error가 수학적으로 완전히 동일한 것은 아닙니다.

---

## 6. Minority Guidance: 생성 제어 방법

측정된 Minority Score를 **Quantile(분위수) 기준**으로 $L$개 구간 $\tilde{l} \in \{0, 1, \dots, L-1\}$ 으로 나누고(각 구간 데이터 수 균형 유지), 노이즈 이미지 $x_t$ 로부터 $\tilde{l}$ 을 예측하는 **Minority Classifier** $p_\psi(\tilde{l} \mid x_t, t)$ 를 별도로 학습합니다. (사전 학습된 Diffusion Model은 재학습하지 않음)

기존 Classifier Guidance(**Eq. (5)**)의 클래스 조건을 $\tilde{l}$ 로 바꾼 최종 수식이 **Eq. (8)** 입니다.

$$
\hat{s}_\theta(x_t, t, \tilde{l}) = s_\theta^*(x_t, t) + w\,\nabla_{x_t}\log p_\psi(\tilde{l} \mid x_t) \tag{8}
$$

- $\tilde{l}$: **얼마나 독특한** 그룹을 목표로 할지 결정
- $w$: 선택한 그룹을 **얼마나 강하게** 따를지 결정

![Figure 3: Impacts of minority class and classifier scale on LOF density](../../assets/minority-guidance/fig3_class_and_scale.png)
*출처: Um et al. (ICLR 2024), **Figure 3** (p.6). 왼쪽: $\tilde{l}=0 \to 50 \to 99$ 로 높일수록 생성 분포의 LOF가 높은(저밀도) 영역으로 이동. 오른쪽: **$\tilde{l}=0$ (가장 흔한 Majority 클래스)으로 고정**한 상태에서 $w=1.0 \to 2.0 \to 5.0$ 으로 키울수록 분포가 더 좁고 낮게(흔한 영역으로) 집중됨.*

### Class-Conditional 확장 (부록 B)
특정 클래스 $c$ (예: `Bald Eagle`, `Water Tower`) 내부에서의 독특함을 유도할 때는 조건부 Score $s_\theta^*(x_t, t, c)$ 를 사용해 확장합니다 (**Eq. (16), (17)**).

$$
l(x_0, c; s_\theta^*) = \mathbb{E}_{q_{\alpha_t}(x_t \mid x_0)}\left[d(x_0, \hat{x}_0(c))\right] \tag{16}
$$

$$
\hat{s}_\theta(x_t, t, c, \tilde{l}) = s_\theta^*(x_t, t, c) + w\,\nabla_{x_t}\log p_\psi(\tilde{l} \mid x_t, c) \tag{17}
$$

![Figure 8: Extended class-conditional minority guidance on ImageNet](../../assets/minority-guidance/fig8_class_conditional.png)
*출처: Um et al. (ICLR 2024), **Figure 8** (p.18). ImageNet 동일 클래스(`Water tower`, `Bald eagle`, `Joystick`, `ESP maker`)에서 Low / Middle / High Minority Class로 변화시킨 생성 결과.*

---

## 7. 주요 실험 결과 (`[Verified]` 원문 대조)

### 7.1 정성 비교 (LSUN-Bedrooms & Brain MRI)

![Figure 4: Sample comparison on LSUN-Bedrooms](../../assets/minority-guidance/fig4_lsun_bedrooms.png)
*출처: Um et al. (ICLR 2024), **Figure 4** (p.7). 왼쪽: StyleGAN / 가운데: ADM Ancestral Sampling / 오른쪽: Minority Guidance (동일 시드).*

![Figure 5: Sample comparison on Brain MRI](../../assets/minority-guidance/fig5_brain_mri.png)
*출처: Um et al. (ICLR 2024), **Figure 5** (p.7). 13,640장 3T T1-weighted Brain MRI(IRB 승인). 왼쪽: StyleGAN2-ADA / 가운데: ADM Ancestral Sampling / 오른쪽: Minority Guidance (뇌 위축 같은 드문 특징이 더 자주 나타남).*

### 7.2 저밀도 영역 도달 확인 (Figure 6)

![Figure 6: Comparison of neighborhood density on LSUN-Bedrooms](../../assets/minority-guidance/fig6_neighborhood_density.png)
*출처: Um et al. (ICLR 2024), **Figure 6** (p.8). LSUN-Bedrooms에서 AvgkNN · LOF · Rarity Score 모두 `DDPM (ours)`(빨강)가 실제 데이터와 기존 샘플러보다 높은(저밀도) 쪽으로 이동.*

### 7.3 정량 비교 (Table 1, p.9 원문 대조)

| 데이터셋 | 방법 | cFID ↓ | sFID ↓ | Precision ↑ | Recall ↑ |
|---|---|---:|---:|---:|---:|
| **CelebA 64×64** | ADM | 75.05 | 16.73 | **0.97** | 0.23 |
| CelebA 64×64 | ADM-ML | 51.66 | 13.04 | 0.94 | 0.31 |
| CelebA 64×64 | BigGAN | 80.41 | 16.51 | **0.97** | 0.19 |
| CelebA 64×64 | Sehwag et al. | 27.97 | 10.17 | 0.82 | **0.42** |
| **CelebA 64×64** | **Ours** | **26.98** | **8.23** | 0.89 | 0.34 |
| **ImageNet 256×256** | ADM | 17.41 | 12.85 | **0.87** | 0.35 |
| ImageNet 256×256 | Sehwag et al. | **13.43** | 9.88 | 0.85 | 0.42 |
| **ImageNet 256×256** | **Ours** | 13.83 | **7.82** | 0.85 | **0.45** |
| **LSUN-Bedrooms 256×256** | ADM | 62.83 | 7.49 | 0.89 | **0.16** |
| LSUN-Bedrooms 256×256 | LDM | 63.61 | 7.19 | **0.90** | 0.13 |
| LSUN-Bedrooms 256×256 | StyleGAN | 56.45 | **5.96** | 0.87 | 0.13 |
| **LSUN-Bedrooms 256×256** | **Ours** | **41.52** | 6.67 | 0.87 | 0.10 |
| **Brain MRI 256×256** | ADM | 21.71 | 14.30 | 0.82 | 0.37 |
| Brain MRI 256×256 | StyleGAN2-ADA | 22.69 | 23.07 | 0.53 | 0.28 |
| **Brain MRI 256×256** | **Ours** | **19.73** | **13.36** | **0.84** | **0.47** |

> *해석 주의*: `LSUN-Bedrooms`에서는 `cFID`가 크게 좋아졌지만 **`Recall`은 `0.16 → 0.10`으로 감소**했습니다. 모든 소수 모드를 고르게 덮기보다 특정 저밀도 영역에 집중했을 수 있다는 신호입니다.

---

## 8. 부록 핵심 Ablation

### 8.1 노이즈 시점 $t$ 선택 (Figure 12, p.25)

![Figure 12: Comparison of minority scores with different perturbation timestep t](../../assets/minority-guidance/fig12_timestep_t.png)
*출처: Um et al. (ICLR 2024), **Figure 12** (p.25).*

- **$t=0.1T$ (너무 작음)**: Majority와 Minority 모두 잘 복원되어 점수 분포($l=0 \dots 9$)가 거의 겹침.
- **$t=0.9T$ (적절함)**: Majority는 복원되고 Minority 특징은 손실되어 구간 분리가 가장 뚜렷함.
- **$t=0.99T$ (너무 큼)**: Majority까지 복원이 어려워져 다시 분리가 약해짐.
- 논문 설정 (p.21): Cosine schedule은 **`t=0.9T`** (예: `T=1000`일 때 `t=900`), Linear schedule은 `t=0.6T` 사용.

### 8.2 기타 확인 사항 (`[Verified]`)
- **데이터 양 축소 (`Table 4`, p.24, CIFAR-10 10K)**: 전체 데이터 `Recall = 0.6254` vs. 20% 데이터 `Recall = 0.5646`. 적은 데이터에서도 기본 DDPM보다 개선되지만 다양성 손실 발생.
- **전체 분포 복원력 (`Table 5`, p.28, CelebA)**: 모든 $\tilde{l}$ 을 균등 선택 + $w=1.0$ 일 때 `cFID 2.93 → 2.91`, `sFID 2.88 → 2.86`.
- **다른 Guidance와의 결합 (`Table 6`, p.28, ImageNet-64)**: 추가 클래스 분류기 scale `0.0 → 1.0 → 2.0 → 4.0` 에 따라 정확도 `46.86% → 87.44% → 96.26% → 99.16%`.

---

## 9. 계산 비용 및 한계점

- **추가 학습·추론 비용 (CIFAR-10, 단일 A100 GPU, p.21)**:
  - Minority 라벨 생성: **약 3분** + Classifier 학습: **약 20분** = 총 **약 23분**
  - 추론 속도 (250 NFE 동일): 기본 Ancestral Sampling **~0.12초/장** vs. Minority Guidance **~0.15초/장**
- **충분한 데이터 필요**: 분위수 그룹 $L$ 이 클수록 각 그룹 샘플이 부족해 분류기 학습이 불안정해짐.
- **복원 오차 ≠ 의미적 희귀성**: 노이즈가 심하거나 학습이 덜 된 샘플, 단순한 표면 질감/배경 복잡도가 큰 샘플도 높은 복원 오차를 낼 수 있음.
- **저밀도 ≠ 고품질**: 저밀도 영역에는 유용한 소수 샘플과 저품질·이상치 샘플이 섞여 있으므로 품질/분포 지표(`cFID`, `Precision`, `Recall`)와 정성 검수를 반드시 함께 확인해야 함.

---

## 10. 핵심 이해도 점검 (클릭해서 정답 보기)

> [!question]- Q1. 이 논문에서 Minority Sample은 무엇을 의미하는가?
> **정답**: 데이터 분포의 **저밀도 영역**에 존재하는 독특한 특징을 가진 샘플. (클래스 수나 해상도·픽셀 수 기준이 아님.)

> [!question]- Q2. Tweedie's Formula는 무엇을 계산하는가?
> **정답**: 노이즈가 추가된 이미지 $x_t$ 가 주어졌을 때 원본 이미지 $x_0$ 의 **사후평균 $\mathbb{E}[x_0 \mid x_t]$**.

> [!question]- Q3. Minority Score가 높은 이미지의 일반적인 특징은 무엇인가?
> **정답**: 원본 $x_0$ 와 Tweedie 복원 결과 $\hat{x}_0$ 사이의 차이($d(x_0, \hat{x}_0)$)가 크다.

> [!question]- Q4. Minority Guidance의 핵심 수식은?
> **정답**: 기존 최적 Score $s_\theta^*(x_t, t)$ 에 Minority Classifier의 로그 확률 Gradient $w\nabla_{x_t}\log p_\psi(\tilde{l} \mid x_t)$ 를 더하는 것 (`Eq. (8)`).

> [!question]- Q5. 논문에서 L1/L2 대신 LPIPS를 선택한 이유는?
> **정답**: L1/L2가 밝기·채도 같은 비의미적 변화에 크게 흔들리는 반면, LPIPS는 이에 상대적으로 덜 민감해 독특한 특징을 더 잘 포착했기 때문 (부록 D.1, p.22).

---

## 11. 한 문장 요약 & 후속 연구 질문

> **한 문장 요약**: Diffusion Model의 다수 편향을 Tweedie 복원 편향으로 설명하고, 원본-복원 차이(Minority Score)를 Classifier Guidance와 결합해 저밀도·소수 영역 생성을 유도하는 연구.

1. **의미적 희귀성 분리**: LPIPS 기반 복원 오차가 단순 배경/표면 복잡도와 진짜 의미적 희귀성을 얼마나 잘 분리하는가?
2. **극소수 데이터 일반화**: 희귀 샘플이 극도로 적은 상황에서도 Classifier 기반 유도가 안정적으로 작동하는가?
3. **도메인 신뢰성**: 생성된 희귀 의료 영상(뇌 위축 등)이 실제 임상 분포와 세밀한 병변 특징을 충분히 보존하는가?

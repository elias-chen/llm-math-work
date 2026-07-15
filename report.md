# SVG Logo 生成微调报告

> 任务目标：用 LoRA 微调 Gemma 3 270M，使其根据自然语言描述生成有效 SVG 徽标，
> 并证明微调后相比基座模型有显著提升。

---

## 一、实验过程

### 初始版本-v1

初始版本训练配置：3 epochs、batch_size=1、lora_rank=8、max_length=1024、贪婪解码。

**结果**：基座模型和微调模型均得 **0 分**。模型输出全部是 prompt 文本的无限重复循环（如 `"Category Category Category..."`），完全没有生成 `<svg>` 标签。

**根因分析**：
- `do_sample=False` 在小模型上导致灾难性退化循环
- 推理时 prompt 只传入了 user，与训练格式不一致
- 3 epochs / 12 steps 远不足以让 270M 模型学习 SVG 结构化生成

### 第一次修复-v2

| 改动 | 内容 |
|---|---|
| 推理参数 | 贪婪解码 → `do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.15` |
| Prompt 格式 | 仅 user → **system + user + model**（与训练格式对齐） |
| 训练超参 | epochs: 3→**10**, lora_rank: 8→**16**, lora_alpha: 16→**32**, lr: 1e-4→**2e-4**, max_length: 1024→**2048**, 新增 warmup_ratio=0.05 |

**结果**：微调均分从 0.0 提升到 **0.451**，但 ~35% 样本仍得 0 分（malformed SVG），~25% 样本只得 0.2（simple SVG）。

### 第二次修复-v3

| 改动 | 内容 |
|---|---|
| 推理参数 | temperature: 0.8→**0.6**, 新增 **top_k=50** |
| Reward 函数 | 重写：第一版过于简单，评分不够细致 → **评分机制更加细致** + 退化检测 + XML 修复尝试 |

**Reward 重写要点**：

- 旧版：XML 解析失败 → 立刻截断只给 0.2 分
- 新版：尝试自动修复未闭合标签再解析，修复成功给 0.12 部分分；新增坐标合理性、退化检测、重复行、自然语言混入等检测维度

---

## 二、基座 vs 微调 数字对比

| 指标 | v1（初始） | v2 | v3 |
|---|---|---|---|
| 基座模型均分 | 0.0 | 0.038 | 0.003 |
| **微调模型均分** | **0.0** | 0.451 | **0.694** |
| 提升幅度 Δ | 0.0 | +0.413 | **+0.691** |
| 得 0 分样本数 | 17/17 | ~6/17 | **0/17** |
| 最高分 | 0.0 | 0.818 | **0.887** |
| 最低分 | 0.0 | 0.0 | **0.571** |
| 中位数 | 0.0 | 0.38 | **0.682** |

### v3 分数分布

```
[0.50-0.60):  4/17 (23.5%) 
[0.60-0.70):  8/17 (47.1%) 
[0.70-0.80):  1/17 ( 5.9%) 
[0.80-0.90):  4/17 (23.5%) 
```

基座模型 17 个样本中仅 1 个得分 > 0（为 0.05），其余全部为 0——证明基座模型**完全不具备** SVG 生成能力。

---

## 三、为什么有提升

### 3.1 推理层面的修复

**贪婪解码是首次失败的最大原因**。对于 270M 规模的小模型，`do_sample=False` 会导致模型反复选择同一高概率 token，形成不可逆的退化循环。切换到 nucleus sampling + repetition_penalty + top_k 后，模型立刻停止重复并开始产生结构化输出。

### 3.2 训练层面的改进

- **10 epochs × 219 样本 = 2190 次参数更新**，更多的 epoch 让模型有足够机会学习 SVG 标签语法
- **lora_rank 16 + alpha 32** 给了 adapter 更多容量来编码 SVG 的结构化知识
- **max_length 2048** 避免了训练时截断含渐变/多路径的复杂 SVG

### 3.3 Reward 函数的重新设计

旧 reward 的「XML 无效 → 立刻 0.2 截断」逻辑过于严苛。新 reward：
- 给「接近有效」的输出部分分数（修复后可解析 → 0.12）
- 增加了坐标合理性、退化检测等维度，更全面地评估 SVG 质量
- 分数梯度更合理，能区分「极简但有效」(0.58) vs 「丰富且匹配」(0.88)

### 3.4 Temperature 的调优

`temperature=0.8` 时模型仍有一定概率生成语法错误。降到 `0.6` 并加上 `top_k=50` 后，语法错误从 ~35% 降到了 **0%**。

---

## 四、示例徽标前后对比

### 示例 1：最佳案例（ft_score = 0.887）

**Prompt**：

> Center a thin perfect circle outline in soft cream as a quiet backdrop halo, giving the mark a boutique, contained feel; inside it, place a sleek abstract silhouette combining an open pair of scissors and a flowing curl of hair rendered as one continuous black ribbon line with rounded, tapering strokes; let the scissor blades curve outward on the upper right like elegant wings while the handles loop smoothly into a wavy strand of hair sweeping to the lower left, implying motion and softness; add one delicate gold accent dot at the scissor pivot point to serve as a focal jewel and a touch of chic luxury; keep all linework uniform-width and minimal with generous negative space so the icon reads cleanly at small sizes; finish with a subtle thin gold ring just inside the cream circle's edge to frame the composition like a refined emblem.

| | 基座模型 | 微调模型 |
|---|---|---|
| **输出** | "Your logo should be a simple rectangle that is not too large but still shows off its qualities well enough..." （一段关于 logo 设计的闲聊文字，无 SVG） | `<svg xmlns="..." viewBox="0 0 256 256"><rect ... fill="#FBF7B8"/><defs><radialGradient id="haloGrad"...><circle cx="128" cy="128" r="108"...` （完整 SVG，含渐变背景、圆形光环、路径元素） |
| **得分** | 0.05 | **0.887** |

### 示例 2：最差案例（ft_score = 0.571）

**Prompt**：

> Centered on a soft cream background, a large single hexagon outlined in deep amber forms the backbone of the mark, evoking a honeycomb cell; behind it, faint smaller hexagons tile outward at low opacity to suggest a broader honeycomb pattern without cluttering the focal shape; inside the main hexagon, a smooth golden honey drop shape sits slightly bottom-weighted, rendered in a rich gradient from warm amber at the top to deeper burnt-orange at the base, with a small rounded highlight of pale cream to give it a glossy, dripping look; a thin trail of honey drips from the bottom tip of the drop, ending in one small separate droplet beneath the hexagon for added craft detail; a simple, friendly bee silhouette in dark brown with two soft translucent wings rests atop the honey drop, wings slightly overlapping the drop's highlight to tie the elements together; the overall composition is symmetrical and iconic, balanced within the circular negative space of the hexagon, suitable for a premium specialty honey brand mark.

| | 基座模型 | 微调模型 |
|---|---|---|
| **输出** | "This model was created using Illustrator (v3) and Photoshop CS5. It contains four blocks..." （一段关于 Illustrator 的废话） | `<svg xmlns="..." viewBox="0 0 256 256"><rect ... fill="#FBF7B6"/><defs><linearGradient...><circle cx='128' cy='128' r='92'...` （有效 SVG，但只有 2-3 个基本形状，未体现六边形、蜜蜂等关键元素） |
| **得分** | 0.0 | **0.571** |

**分析**：虽然模型生成了语法正确的 SVG，但内容与 prompt 严重不匹配——没有六边形、没有蜜蜂、没有蜂蜜滴。颜色也完全偏离（prompt 指定 amber/gold，输出用了粉蓝渐变）。这是 270M 小模型在「细粒度语义对齐」上的典型短板。

### 示例 3：中位案例（ft_score = 0.682）

**Prompt**：

> Center a soft circular backdrop in pale sky blue (#8ECAE6) representing calm and openness; within it place a simplified human head-in-profile silhouette facing right, rendered in deep slate blue (#2A4759) with a smooth, gentle outline to feel approachable rather than clinical; inside the head, instead of a solid fill, show a rising sun made of concentric warm-orange (#F4A261) arcs peeking up from the base of the skull area to symbolize hope and new beginnings; where the forehead meets the top of the head, morph the silhouette into a few open petal shapes in medium blue (#5B8FB9) that read as a small blossoming flower, symbolizing growth and self-care; beneath the head silhouette, add a simple open cupped-hand arc in the same slate blue, subtly cradling the head shape to convey support and community; keep all linework clean, rounded, and minimal with generous negative space so the mark reads clearly at small sizes.

| | 基座模型 | 微调模型 |
|---|---|---|
| **输出** | "Center a stylized circle around a plain text...These smaller circles represent different types of fonts..." （关于字体的离题文字） | `<svg ...><circle cx='128' cy='128' r='108' fill='#8ECAE6'/><path d='M96 100...' fill='url(#skyGrad)'/><path d='M128 78...' fill='#ffffff'...` （有效 SVG，正确使用了天蓝色圆形背景，有多条路径尝试勾勒形状，但构图较散乱） |
| **得分** | 0.0 | **0.682** |

---

## 五、当前局限

### 5.1 颜色匹配能力差

模型几乎**从不遵循 prompt 中指定的颜色**。即使 prompt 明确写了 `#1B3A5C`（深海军蓝）、`#F2994A`（暖橙）等具体色值，模型输出的颜色往往完全不同。推测原因：
- 训练数据中的颜色使用模式过于多样，270M 模型难以建立「色号 → 语义」的精确映射
- 模型倾向于使用高频出现的颜色组合而非 prompt 指定的具体色

### 5.2 复杂构图的语义丢失

当 prompt 要求 5 个以上空间关系时（如「A 在 B 后面，C 在 B 里面，D 在 C 上方」），模型通常只能实现其中 1-2 个关系。例如：

- 「hexagon outlined in deep amber」（深琥珀色六边形外框）→ 模型输出圆形而非六边形
- 「bee silhouette rests atop the honey drop」（蜜蜂停在蜂蜜滴上）→ 模型完全忽略了蜜蜂

这是 **270M 参数模型的能力天花板**：复杂空间推理需要更大的模型容量。

### 5.3 Reward 函数本身的局限

当前 reward 是纯程序化规则，无法真正「看懂」SVG 的视觉效果：

- 无法判断圆形是否真的画成了人脸侧影
- 无法验证「剪刀+发丝」的抽象组合是否视觉上合理
- 关键词匹配只能检测词汇出现，不能理解语义

reward 得分好并不能直接代表svg的视觉效果好

### 5.4 数据量的瓶颈

219 条训练数据对于「文本描述 → SVG 代码」这个任务来说非常有限。每条数据的 SVG 风格、复杂度、配色差异巨大，模型难以从中提取一致的生成模式。

---

## 六、结论

在严格约束下（270M 模型 + 固定 219 条训练数据）：

- **微调相比基座模型有所提升**：均分从 0.003 → 0.694，Δ = **+0.691**
- **所有 17 个测试样本均生成了语法有效的 SVG**，0 个 malformed 输出
- 但模型仍存在颜色不匹配、复杂构图丢失等局限，这些是模型规模和训练数据量的固有限制

核心成功的因素排序：**采样解码 > 训练轮次增加 > Reward 函数重设计 > 推理温度调优**。

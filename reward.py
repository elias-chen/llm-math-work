# reward.py
import xml.etree.ElementTree as ET
import re

def calculate_reward(prompt, response_text):
    """
    评估生成的 SVG 徽标质量，分值范围 0 ~ 1.0。

    评分维度（共 7 个，满分 1.0）：
      1. SVG 结构完整性   (0~0.20) — 是否有 <svg> 标签、是否闭合、有无 xmlns/viewBox
      2. XML 语法有效性   (0~0.25) — 完整解析 vs 部分恢复 vs 不可解析
      3. 元素丰富度       (0~0.20) — 图形元素数量和类型多样性
      4. 颜色多样性       (0~0.15) — 独立颜色数量和渐变使用
      5. 坐标合理性       (0~0.10) — 元素是否在 viewBox 范围内、无极端越界
      6. 关键词覆盖       (0~0.10) — prompt 中有意义词汇在 SVG 中的体现
      7. 退化检测（扣分） — 重复元素、代码中混入自然语言文本
    """
    score = 0.0

    # ============================================================
    # SVG 结构完整性 (0 ~ 0.20)
    # ============================================================
    svg_open = re.search(r'<svg\b[^>]*>', response_text, re.IGNORECASE)
    svg_close = re.search(r'</svg>', response_text, re.IGNORECASE)

    if not svg_open:
        return 0.0  # 完全没有 SVG 标签

    score += 0.05  # 找到了 <svg> 开头

    if svg_close:
        score += 0.05  # 正确闭合

    svg_tag_text = svg_open.group(0)
    if 'xmlns' in svg_tag_text.lower():
        score += 0.05  # 有命名空间声明
    if 'viewbox' in svg_tag_text.lower():
        score += 0.05  # 有 viewBox

    # 提取 SVG 内容（从 <svg 到 </svg>）
    if svg_close:
        svg_start = svg_open.start()
        svg_end = svg_close.end()
        svg_text = response_text[svg_start:svg_end]
    else:
        # 没有闭合标签，取 <svg ... > 到文本末尾作为近似
        svg_text = response_text[svg_open.start():]

    # ============================================================
    # XML 语法有效性 (0 ~ 0.25)
    # ============================================================
    xml_valid = False
    xml_partial = False

    try:
        clean_svg = svg_text.strip()
        ET.fromstring(clean_svg)
        xml_valid = True
        score += 0.25
    except ET.ParseError as e:
        # 尝试修复常见问题后再次解析
        fixed = _attempt_xml_fix(svg_text)
        if fixed:
            try:
                ET.fromstring(fixed)
                xml_partial = True
                score += 0.12  # 修复后可解析，给部分分
            except ET.ParseError:
                pass

        if not xml_partial:
            # 无法解析，如果内容看起来像 SVG，给最低分
            shape_check = re.findall(r'<(path|circle|rect|ellipse|line|polygon|polyline)\b',
                                     svg_text, re.IGNORECASE)
            if len(shape_check) >= 1:
                score += 0.05  # 有绘图元素，只是格式有问题

    # ============================================================
    # 元素丰富度 (0 ~ 0.20)
    # ============================================================
    shape_tags = r'<(path|circle|rect|ellipse|line|polygon|polyline)\b'
    elements = re.findall(shape_tags, svg_text, re.IGNORECASE)
    element_count = len(elements)

    # 统计不同元素类型数
    unique_types = len(set(e.lower() for e in elements))

    if element_count == 0:
        pass  # 不加分
    elif element_count <= 2:
        score += 0.05  # 极简
    elif element_count <= 5:
        score += 0.10  # 简单
    elif element_count <= 15:
        score += 0.15  # 适中
    elif element_count <= 30:
        score += 0.18  # 丰富
        if unique_types >= 3:
            score += 0.02  # 类型多样性奖励
    else:
        score += 0.12  # 元素过多，判定为噪声

    # ============================================================
    # 颜色多样性 (0 ~ 0.15)
    # ============================================================
    hex_colors = set(re.findall(r'#(?:[0-9a-fA-F]{3}){1,2}\b', svg_text))
    named_colors = set(re.findall(r'\b(?:fill|stroke)=["\'](?!url\(|none)([a-zA-Z]+)["\']',
                                  svg_text))
    all_colors = hex_colors | named_colors

    if len(all_colors) >= 5:
        score += 0.15
    elif len(all_colors) >= 3:
        score += 0.12
    elif len(all_colors) >= 2:
        score += 0.08
    elif len(all_colors) == 1:
        score += 0.04

    # 渐变奖励
    if re.search(r'<(linearGradient|radialGradient)\b', svg_text, re.IGNORECASE):
        score += 0.03 if len(all_colors) >= 2 else 0.01

    # ============================================================
    # 坐标合理性 (0 ~ 0.10)
    # ============================================================
    # 提取所有数值坐标，检查是否在 viewBox「0 0 256 256」的合理范围内
    all_numbers = [float(n) for n in re.findall(r'(?<![a-zA-Z])-?\d+\.?\d*(?![a-zA-Z])', svg_text)
                   if float(n) != 0]  

    if all_numbers:
        within_bounds = sum(1 for n in all_numbers if -100 <= n <= 500)
        ratio = within_bounds / len(all_numbers)

        if ratio >= 0.95:
            score += 0.10
        elif ratio >= 0.80:
            score += 0.06
        elif ratio >= 0.60:
            score += 0.03

    # ============================================================
    # 关键词覆盖度 (0 ~ 0.10)
    # ============================================================
    keywords = re.findall(r'\b[a-zA-Z]{3,}\b', prompt.lower())
    stop_words = {'the', 'and', 'for', 'with', 'logo', 'design', 'detailed',
                  'vector', 'flat', 'that', 'this', 'from', 'your', 'have',
                  'like', 'just', 'more', 'also', 'than', 'its', 'not', 'but',
                  'all', 'are', 'has', 'had', 'was', 'been', 'can', 'will'}
    meaningful = [w for w in keywords if w not in stop_words]

    if meaningful:
        matched = sum(1 for w in meaningful if w in svg_text.lower())
        coverage = matched / len(meaningful)
        score += coverage * 0.10

    # ============================================================
    # 退化检测（负分）
    # ============================================================
    penalty = 0.0

    # 检测重复，检测复读现象
    lines = svg_text.split('\n')
    for i in range(len(lines) - 4):
        if lines[i].strip() and lines[i] == lines[i+1] == lines[i+2] == lines[i+3] == lines[i+4]:
            penalty += 0.15
            break

    # 检测自然语言文本混入 SVG 代码中
    # 如果在 SVG 标签之间存在非 XML 属性值）
    text_inside_svg = svg_text
    # 移除标签和属性
    stripped = re.sub(r'<[^>]+>', ' ', text_inside_svg)
    stripped = re.sub(r'["\'][^"\']*["\']', ' ', stripped)
    words = re.findall(r'\b[a-zA-Z]{4,}\b', stripped)
    if len(words) > 15:
        penalty += 0.10  # SVG 内混入大量自然语言文本

    # 检测 SVG 过短
    if len(elements) <= 1 and len(all_colors) <= 1:
        penalty += 0.05

    score = max(0.0, score - penalty)

    return round(min(score, 1.0), 4)


def _attempt_xml_fix(svg_text: str) -> str | None:
    """
    修复常见的 XML 语法错误，使 ET.fromstring 能够解析。
    返回修复后的文本，如果无法修复则返回 None。
    """
    fixed = svg_text.strip()

    # 移除 SVG 外的多余文本
    m = re.search(r'<svg.*?</svg>', fixed, re.DOTALL | re.IGNORECASE)
    if m:
        fixed = m.group(0)

    # 修复未闭合的标签     
    void_tags = ['path', 'circle', 'rect', 'ellipse', 'line', 'polygon', 'polyline', 'stop']
    for tag in void_tags:
        fixed = re.sub(
            rf'<({tag})\b([^>]*[^/])>\s*(?!</\1>)',
            r'<\1\2/>',
            fixed,
            flags=re.IGNORECASE
        )

    # 修复缺少引号的属性值
    fixed = re.sub(r'=(\d+)([\s/>])', r'="\1"\2', fixed)

    try:
        ET.fromstring(fixed)
        return fixed
    except ET.ParseError:
        return None


# reward.py 自测
if __name__ == "__main__":
    # 测试1: 完美 SVG
    test_prompt = "A blue circle logo with gradient"
    test_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<defs><linearGradient id="g"><stop offset="0" stop-color="#00F"/>'
        '<stop offset="1" stop-color="#008"/></linearGradient></defs>'
        '<circle cx="128" cy="128" r="80" fill="url(#g)"/>'
        '<circle cx="100" cy="100" r="20" fill="#FFF"/>'
        '<rect x="60" y="60" width="30" height="30" fill="#FF0"/>'
        '</svg>'
    )
    print(f"测试1 (完美SVG): {calculate_reward(test_prompt, test_svg)}")

    # 测试2: 极简 SVG（只一个圆）
    test_svg2 = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="40" fill="#0000FF"/></svg>'
    print(f"测试2 (极简SVG): {calculate_reward(test_prompt, test_svg2)}")

    # 测试3: 无 SVG 标签
    test_svg3 = "This is a blue circle. It looks nice."
    print(f"测试3 (无SVG): {calculate_reward(test_prompt, test_svg3)}")

    # 测试4: 语法有误但可修复
    test_svg4 = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="40" fill="#0000FF"><path d="M10 10 L50 50" stroke="#FF0"></svg>'
    print(f"测试4 (语法错误可修复): {calculate_reward(test_prompt, test_svg4)}")

    # 测试5: 渐进色 + 多元素
    test_prompt5 = "A warm orange sun with teal waves below"
    test_svg5 = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<circle cx="128" cy="100" r="50" fill="#F2994A"/>'
        '<path d="M20 180 Q70 160 120 180 Q170 200 220 180 L220 256 L20 256Z" fill="#2EC4B6"/>'
        '<path d="M20 200 Q70 185 120 200 Q170 215 220 200 L220 256 L20 256Z" fill="#1A8C7A"/>'
        '</svg>'
    )
    print(f"测试5 (渐进+多元素): {calculate_reward(test_prompt5, test_svg5)}")
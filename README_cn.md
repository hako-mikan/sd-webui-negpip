# NegPiP - Negative Prompt in Prompt
[<img src="https://img.shields.io/badge/lang-Egnlish-blue.svg?style=plastic" height="25" />](README.md)
[<img src="https://img.shields.io/badge/言語-日本語-green.svg?style=plastic" height="25" />](README_jp.md)
[<img src="https://img.shields.io/badge/语言-中文-red.svg?style=plastic" height="25" />](README_cn.md)
[<img src="https://img.shields.io/badge/Support-%E2%99%A5-magenta.svg?logo=github&style=plastic" height="25" />](https://github.com/sponsors/hako-mikan)


在 SD WebUI 中允许使用反向咒语（提示词）

## 更新 2026.12.30.2200(JST)
- 在 Anima、Z-Image 和 MOSS-Image 上，词语现在保留在提示词中，只改变其权重。写入多个负向词时画面不再崩坏 (#78, #79)。相同的提示词会得到与之前不同的图像，[详细](#animaz-image-和-moss-image)
- 在 Z-Image 和 MOSS-Image 上，`(word:1.3)` 这样的正权重也会生效
- 在这三个模型上，写在反向咒语中的负权重现在会生效（之前会被忽略）

## 更新 2026.10.25.0000(JST)
- 支持 Forge NEO 的 MOSS-Image
- 修复较新的 Forge NEO 文本编码器下出现 `'Qwen06Engine' object has no attribute 'tokenize_line'` 错误的问题 (#73, #74)
- 修复 Anima 上批次大小大于 1 时出错的问题 (#71)
- CFG 大于 1 时，Forge NEO 将正向与反向咒语合并计算的情况下，反向咒语不再受到影响
- 修复 Forge NEO 文本编码器更新后，Z-Image 和 Krea2 上的负向词连同 `(word:1.0)` 的括号被当作普通文本编码的问题

# 摘要
该扩展增强了 SD WebUI 的 提示 和 交叉注意力 功能，允许在常规咒语中使用反向咒语，在反向咒语中使用正向咒语。通常情况下，不需要的元素会被放置在反向咒语中，但反向咒语在计算中不一定会产生重大影响。有了这一扩展，就可以使用效果与常规咒语相当的反向咒语。通过在咒语中加入反向效果，即使是以前在反向咒语中数值增加过多而可能崩溃的咒语，也能获得更强的效果。

# 使用
选中“Active”复选框后，该插件将生效。在提示词输入框中，输入负值（如`(word:-1)`）时会产生反向作用。它也适用于反向咒语，在这种情况下，它将产生正向效应。

### 关于权重
如果看不到效果，请调大数值。权重不是开关而是强度，所需的大小因模型而异。小于 1 的权重往往完全没有作用，**在较新的 XL 模型上经常需要 2 以上**才会出现效果。请按 `-1` → `-1.5` → `-2` → `-3` 的顺序逐步调大，直到目标元素消失。如果在目标消失之前画面就先崩坏，说明该词可能并不是产生这个元素的词，请改用真正承载该概念的词。

在 **Krea2 上权重不起作用**，只有正负号有效：`-0.01` 和 `-10` 会得到相同的图像。Krea2 是 single stream 模型，NegPiP 的 token 与图像 token 处在同一条残差流中，而每个 block 的开头都会对整条流做一次 RMS norm。施加在 value 上的缩放在下一个 block 看到它之前就被归一化掉了，只剩下方向。在 Krea2 上请把它当作开关使用。

#### Anima、Z-Image 和 MOSS-Image
在这些模型上（仅限 Forge NEO），`(word:-1)` 会保留在提示词中的原位置，只反转该词对画面的作用。通常 `-1` 就足够了。模型自行画出的元素可以消除，但提示词其他部分明确要求的元素无法消除。

- Z-Image 和 MOSS-Image 本来会忽略强调语法，但在 NegPiP 启用时，可以用 `(word:1.3)` 加强、用 `(word:0.5)` 减弱某个词。Anima 自带强调功能。
- Settings > NegPiP 中分别有对应的开关。关闭第一个后，会恢复为之前的方式（将词语单独编码后附加到提示词末尾），得到与旧版本相同的图像。
- 使用 Regional Prompter 划分区域且其自带的 NegPiP 关闭时，使用之前的方式。

这是根据“gothic dress”的提示创建的。尽管在否定提示中包含了`(black:1.8)`，但它仍然是黑色的。要完全消除`gothic`一词的黑色似乎是不可能的。

![image1](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample.jpg)

下图在 NegPiP 中使用`(black:-1.8)`创建，不再是黑色。

![image2](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample2.jpg)

顺带一提，这是不使用 NegPiP 或负面提示时的结果。
![image2](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample3.jpg)

## 魔法花公
魔法花公就是带有花花公子属性的魔法少男，但是想要召唤他异常困难。这是因为它需要魔法少女（magical girl）和花花公子（dandy）共存。但dandy属性却很弱。girl属性很坚强。非常强。所以，dandy最终还是输了。即使在反向中输入`(girl:1.8)`，花花公子也还算是不会出现。
![](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample4.jpg)

因此，可能有必要在正向咒语中输入`(girl:-1.6)`来削弱 girl。
![](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample5.jpg)

## 在Txt2Img/Img2Img标签中不显示扩展
在Web-UI中，转到Settings > NegPiP。  
勾选"Hide in Hide in Txt2Img/Img2Img tab"选项。  
如果您勾选此选项，Settings中的"Active"将生效。

## 通过 API 使用的方法
通过 API 使用此扩展时，使用以下格式。
```
"alwayson_scripts": {
	"NegPiP": {
		"args": [True]
}}
```

## 关于与ADetailer的同时使用
在Web-UI中，前往“Settings” > “ADetailer”。  
在标有"Script names to apply to ADetailer (separated by comma)"”的文本框末尾添加“,negpip”。  
点击“Apply Settings”。 

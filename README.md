# NegPiP - Negative Prompt in Prompt
[<img src="https://img.shields.io/badge/lang-Egnlish-blue.svg?style=plastic" height="25" />](README.md)
[<img src="https://img.shields.io/badge/言語-日本語-green.svg?style=plastic" height="25" />](README_jp.md)
[<img src="https://img.shields.io/badge/语言-中文-red.svg?style=plastic" height="25" />](README_cn.md)
[<img src="https://img.shields.io/badge/Support-%E2%99%A5-magenta.svg?logo=github&style=plastic" height="25" />](https://github.com/sponsors/hako-mikan)


Extension for Stable Diffusion web-ui enables negative prompt in prompt

## Update 2026.12.30.2200(JST)
- on Anima, Z-Image and MOSS-Image the words now stay in the prompt and only their weight is changed there. Several negative words no longer break the picture (#78, #79). The same prompt gives a different picture than before, [Detail](#anima-z-image-and-moss-image)
- on Z-Image and MOSS-Image positive weights such as `(word:1.3)` work as well
- on these three models negative weights in the negative prompt are now used, they had no effect before

## Update 2026.10.25.0000(JST)
- support MOSS-Image in Forge NEO
- fix the error with the text encoders of recent Forge NEO (`'Qwen06Engine' object has no attribute 'tokenize_line'`, #73, #74)
- fix the error with a batch size above 1 on Anima (#71)
- with a CFG above 1, the negative prompt is no longer affected when Forge NEO batches it together with the prompt
- on Z-Image and Krea2 the negative words were encoded with their `(word:1.0)` brackets as plain text since the Forge NEO text encoder update, they are encoded as the word alone again

## Update 2026.09.04.20:00(JST)
- note that on Krea2 only the sign of the weight has an effect
- support Anima and Krea2 in Forge NEO
- the weight is now applied on the models with an LLM text encoder (Z-Image, Anima, Krea2), where it was previously almost ignored
- Krea2 及び Animaに対応しました。
- Krea2 はアーキテクチャの仕様上強度が意味をなさないのでマイナスがついている値なら効果はほとんど変わりません

## Update 2025.11.30.0100(JST)
- support Z-Image in Forge NEO

## Update 2023.10.29.2100(JST)
- Option to hide this extention in t2i/i2i tab [Detail](#hide-this-extention-in-text2imgimg2img-tab),[詳細](README_jp.md#txt2imgimg2imgタブで拡張を表示しない),[解释](README_cn.md#在txt2imgimg2img标签中不显示扩展)

### [For users of ADetailer](#for-users-of-adetailer)/[ADetailerとの併用について](README_jp.md#adetailerとの併用について)/[关于与ADetailer的同时使用](README_cn.md#关于与adetailer的同时使用)

# Overview
This extension enhances the stable diffusion web-ui prompts and cross-attention, allowing for the use of prompts with negative effects within regular prompts and prompts with positive effects within negative prompts. Typically, unwanted elements are placed in negative prompts, but negative prompts may not always have a significant impact in calculations. With this extension, it becomes possible to use negative prompts with effects comparable to regular prompts. This enables stronger effects even for words that might have collapsed when their values were increased too much in negative prompts before, by incorporating negative effects into the prompts.

# Instructions
By checking the "Active" box, it will become effective. In the prompt input screen, entering a negative value like `(word:-1)` will give it a negative effect. It also works with negative prompts, in which case it will have a positive effect.

### About the weight
If nothing seems to change, raise the value. The weight is a strength, not a switch, and how much is needed depends heavily on the model. Values below 1 often do nothing at all, and **with recent XL models a value of 2 or more is frequently required** before the effect becomes visible. Raise it step by step, `-1` -> `-1.5` -> `-2` -> `-3`, until the element disappears. If the image starts to break down before the element goes away, that word is probably not the one producing it; try the word that actually carries the concept instead.

On **Krea2 the weight has no effect** and only the sign does: a value of `-0.01`
and a value of `-10` give the same image. Krea2 is a single stream model, so the
NegPiP tokens ride in the same residual stream as the image tokens, and every
block starts with an RMS norm over that stream. Whatever scale is put on the
value vectors is normalised away again before the next block sees it, leaving
only the direction. Use it as a switch there.

#### Anima, Z-Image and MOSS-Image
On these models (Forge NEO only) `(word:-1)` stays where it is in the prompt, and only what it adds to the picture is turned around. `-1` is usually enough. A word can be removed when the model draws it on its own account, but not when another part of the prompt asks for it.

- On Z-Image and MOSS-Image, which ignore emphasis otherwise, `(word:1.3)` strengthens a word and `(word:0.5)` weakens it while NegPiP is active. Anima has an emphasis of its own.
- Settings > NegPiP has a switch for each of the two. Turn the first one off to get the pictures of the previous version, where the words were encoded on their own and appended to the prompt.
- When Regional Prompter divides the picture and its own NegPiP is off, the previous way is used.

This was created with the prompt "gothic dress". Despite including `(black:1.8)` in the negative prompt, it's still black. It seems impossible to completely eliminate the blackness of word `gothic`.

![image1](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample.jpg)

Following image created using `(black:-1.8)` in the prompt with NegPiP. It's no longer black.

![image2](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample2.jpg)

By the way, this is what happens when you don't use either NegPiP or negative prompts.
![image2](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample3.jpg)

## Magical Dandy
Magical Dandy is a magical dandy. Summoning a magical dandy is very difficult. That's because it requires coexistence of a magical girl and a dandy. But the dandy is weak. The girl is strong. Very strong. So the dandy ends up losing. Even if you put `(girl:1.8)` in the negative prompt, it won't come up. 
![](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample4.jpg)

Therefore, it may be necessary to input `(girl:-1.6)` in the prompt to remove the girl.
![](https://github.com/hako-mikan/sd-webui-negpip/blob/imgs/sample5.jpg)

## Hide this extention in text2img/img2img tab
In the Web-UI, go to Settings > NegPiP.  
Check the "Hide in Hide in Txt2Img/Img2Img tab" option.  
If you check this, the "Active" in Settings will be effective.  

## How to Use via API
The following format is used when utilizing this extension via the API.

```
"alwayson_scripts": {
	"NegPiP": {
		"args": [True]
}}
```

## For users of ADetailer
In the Web-UI, go to Settings > ADetailer.  
Add ",negpip" to the end of the text box labeled "Script names to apply to ADetailer (separated by comma)"  
Click "Apply Settings.  

### Update 2023.09.05.2000(JST)
- Prompt Edittingに対応
- Regional Prompterに対応(最新版のRegional Prompterが必要)
- 負の値を入れていないときでも有効化したときに生成結果が変わる問題を修正

- Supports Prompt Editing
- Supports Regional Prompter (latest version of Regional Prompter required)
- Fixed the issue where generated results change even when negative values are not entered

- 支持Prompt Editting
- 支持区Regional Prompter(需要最新版Regional Prompter)
- 修复了即使没有输入负值时激活也会改变生成结果的问题


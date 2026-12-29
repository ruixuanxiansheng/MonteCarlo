# 酒馆战棋蓝调娜迦平衡分析

怎样压低蓝调娜迦的后期上限，同时保住前期爆发和其他阵容的强度？这个 Python 项目用蒙特卡洛模拟比较三种调参思路，并检验提前升本与先买战力两种运营策略。

**建议优先试调熔岩潜伏者的增益留存率。** 在标准对手环境中，将模型里的留存率从 35% 调至 20%，第 12 回合战力 P90 从 206.49 降至 193.12，第 4 回合胜率仅下降 0.125 个百分点。未使用熔岩的三个对照阵容胜率保持不变。

![原配置与留存率调整后的逐回合胜率和战力 P90](examples/patch_curves.png)

## 为什么优先改留存率

以下比较以蓝调、沙锤、熔岩三核阵容为主，每个方案模拟 40,000 条路径。P90 表示战力分布的第 90 百分位。胜率变化按百分点计算。

| 标准环境下的候选改动 | 第 4 回合胜率变化 | 第 12 回合战力 P90 变化 | 无熔岩分支最差胜率变化 |
| --- | ---: | ---: | ---: |
| 熔岩增益留存率 35% → 20% | −0.125 | −6.47% | 0.00 |
| 蓝调成长系数 0.10 → 0.07 | −0.105 | −6.38% | −1.59 |
| 沙锤施法倍率 2.0 → 1.5 | −0.785 | −13.41% | −3.90 |

降低蓝调成长也能接近预期降幅，但会波及其他蓝调阵容。调整熔岩留存的影响更集中，代价是带熔岩的蓝调双核阵容末回合胜率也下降了 1.27 个百分点。下一步应重点复测这条分支。

[查看四种环境的结果](examples/patch_summary.csv)　[查看参数敏感性](examples/parameter_sensitivity.csv)　[查看双参数组合](examples/two_parameter_grid.csv)

## 复现实验

使用 Python 3.10 或以上版本。建议在独立虚拟环境中运行。图表需要支持中文的字体，例如微软雅黑、黑体或 Noto Sans CJK SC。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python naga_balance_lab.py --runs 500 --output-dir quick_results
python naga_balance_lab.py --output-dir portfolio_results
```

500 条路径适合检查流程。正式比较使用默认的 40,000 条路径，查看 `portfolio_results/patch_summary.csv` 的 `pass` 列和 `patch_turns.csv` 的逐回合结果。`lab_results.json` 记录参数、依赖版本以及代码和配置文件的校验值。

如需测试其他方案，编辑 [example_patch.json](example_patch.json)，例如改成 `{"retention": 0.25}`，然后运行第一条命令。第二条命令单独比较 25 种阵容，生成成长曲线和交互收益报告。

```bash
python naga_balance_lab.py --patch example_patch.json --output-dir custom_results
python naga_monte_carlo.py --config naga_config.json --output-dir classic_results
```

## 实验方法与适用范围

- **配对比较**　调参前后共用每条路径的来牌、资源、对手和战斗随机数。逐局计算胜负差，使用正态近似估算 95% 配对置信区间。
- **验收条件**　第 4 回合胜率差的区间下界至少为 −1 个百分点，第 12 回合 P90 至少降低 5%，三个无熔岩分支的末回合胜率降幅均不超过 0.5 个百分点。
- **复验**　保留原种子、切换种子、增强对手、改用合成阵容快照，分别检验候选方案。只改变对手强度会改变胜率，但不会直接改变己方战力分布。
- **运营取舍**　[运营模拟](naga_economy.py)中，标准环境下早升本路线提前一回合达到 50% 成型率，先买战力路线的末回合存活率则高出 2.07 个百分点。成型率以全部初始路径为分母，淘汰后不能继续成型。[查看运营结果](examples/economy_summary.csv)

[基础模型](naga_monte_carlo.py)按攻防属性估算战力，再根据双方的战力比模拟胜负。[平衡实验](naga_balance_lab.py)读取[阵容配置](naga_config.json)和[实验配置](portfolio_config.json)。留存率、成长系数、商店命中率等均为自定义参数。结果只用于比较模型内的方案，无法据此推断实际天梯胜率。

卡牌参照第 4 赛季发布版。历史星级、身材及卡牌文本的出处见暴雪 [26.2](https://hearthstone.blizzard.com/en-us/news/23935322/26-2-patch-notes)、[23.2](https://hearthstone.blizzard.com/en-us/news/23784375)、[24.2.2](https://hearthstone.blizzard.com/en-us/news/23852686) 和 [27.2](https://hearthstone.blizzard.com/en-us/news/23987537/27-2-patch-notes) 公告。

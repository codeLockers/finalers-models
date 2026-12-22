# 跨意图多操作语料及导出

[`mixed_intents.jsonl`](mixed_intents.jsonl) 保存一句话包含多个独立意图时的原始输入和完整标注。当前有 **100 条**人工样本：账单、资产账户增删改查、提醒、待办的组合均有覆盖，其中包含账单与资产账户同时出现的句子。

JSONL 是标注源数据；默认导出到 [`../labeling/mixed_intents_data.txt`](../labeling/mixed_intents_data.txt)，随后使用 `-i data/labeling` 训练时会读取这份多标签文本。

## 文件格式

使用 UTF-8 JSONL，每行一个完整 JSON 对象：

```json
{"text":"今天吃早饭花了50元，明早提醒我带饭盒","intents":["transaction_create","reminder_create"],"routing_label":"transaction_create"}
```

| 字段 | 类型 | 约定 |
| --- | --- | --- |
| `text` | 非空字符串 | 保留用户原始整句，包括语序、省略、口语和标点；不预先拆句 |
| `intents` | 字符串数组 | 完整意图标注，至少包含两个不同类别；每个标签只写一次 |
| `routing_label` | 字符串或 `null` | 暂存的单路由提示；非空值必须属于 `intents`，不代表全部意图 |

支持的类别是 `asset_account_create`、`asset_account_query`、`asset_account_update`、`asset_account_delete`（记账本资产/负债账户的增删改查和管理）、`transaction_create`（明确新增单笔流水）、`transaction_list`（按周期汇总/统计流水）、`reminder_create`（明确创建提醒）、`reminder_list`（查询、修改、暂停/恢复、删除等提醒管理）、`todo_create`（创建待办事项，含清单/分组、子任务）和 `todo_list`（查询、修改、完成、删除等非创建操作）。数组按上述顺序保存，顺序不表示用户操作顺序；脚本仍兼容旧输入中的 `accounting` 和 `asset_account` 标签。

“创建账户”标 `asset_account_create`，“查询余额/账户列表”标 `asset_account_query`，“更新余额、改名、改备注、恢复账户”标 `asset_account_update`，“删除、移除、归档、隐藏账户”标 `asset_account_delete`；“早餐花了50元、工资到账8000元、补记停车费”等明确新增单笔流水标 `transaction_create`，“这个月外卖一共四百三”等周期汇总标 `transaction_list`。只有同一句包含两个独立请求时才同时标两个类别；同一句出现多个账户 CRUD 动作时也分别保留对应标签。

## 标注边界

- “记录午饭30元，并提醒我明天开会”包含 `transaction_create`、`reminder_create`。
- “在账本新建支付宝账户，再提醒我核对余额”包含 `asset_account_create`、`reminder_create`。
- “新建现金账户，同时记录晚饭支出”包含 `asset_account_create`、`transaction_create`。
- “新建中行账户；归档旧旅行卡；记录买书42元”包含 `asset_account_create`、`asset_account_delete`、`transaction_create`。
- “把创建支付宝账户加入待办”只有 `todo_create`；“提醒我明天记账”只有 `reminder_create`，这类单意图句不放入本文件。
- 咨询账单统计、支付状态或如何操作软件，不自动标为 `transaction_create` / `transaction_list`；咨询如何创建资产账户也不自动标为 `asset_account_create`。

`routing_label` 只做暂存的分流提示：流水记录句使用 `transaction_create`，账户操作句使用对应的 `asset_account_*` 标签；只有提醒创建或提醒管理标签与 `todo_create` / `todo_list` 组合时可为 `null`。它不决定导出的标签，`null` 也不表示 unknown。

## 导出多标签 fastText 文本

从项目根目录运行：

```bash
make export-mixed-intents
python3 scripts/export_mixed_intents.py --input data/annotations/mixed_intents.jsonl --output /tmp/mixed_intents.txt
```

脚本仅使用 Python 标准库。每条原句只输出一次，保留 `intents` 的全部标签，并按 `asset_account_create`、`asset_account_query`、`asset_account_update`、`asset_account_delete`、`transaction_create`、`transaction_list`、`reminder_create`、`reminder_list`、`todo_create`、`todo_list` 排序：

```text
__label__transaction_create __label__reminder_create 今天吃早饭花了50元，明早提醒我带饭盒
__label__asset_account_create __label__reminder_create 在账本新建支付宝账户，再提醒我核对余额
__label__asset_account_create __label__asset_account_delete __label__transaction_create 新建中行账户；归档旧旅行卡；记录买书42元
```

导出前会校验字段、标签、重复文本、控制字符和 fastText 标签注入；全部记录成功后才原子替换输出文件。默认训练目录目前包含 100 行混合语料；JSONL 与导出文本不重复计数。 `record_create` 当前只覆盖日报和体重记录；周报、健康指标、日记、会议纪要、证件/联系信息等其他记录请求标 `unknown`。

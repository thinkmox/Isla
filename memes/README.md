# memes/ 表情包素材目录（night25-meme）

Isla 的表情包素材由 owner 自备投放，仓库只交付目录约定与 manifest
模板（`manifest.example.json`）。

## 目录约定

```
memes/
├── manifest.json        # 类别声明（从 manifest.example.json 复制改）
├── shy/                 # 每个类别一个目录，目录名 = tag
│   ├── a.png
│   └── b.gif
├── happy/
├── clever/
└── awkward/
```

- 图片后缀支持：`.png` `.jpg` `.jpeg` `.gif` `.webp`（大小写不敏感）。
- 每个类别目录至少放 1 张图；空目录/缺目录 = 该类别命中时不附图
  （纯文本照常回复，不报错）。
- `enabled: false` 的类别不注入协议块、不参与选图。

## 开启步骤

1. `cp memes/manifest.example.json memes/manifest.json` 并按需增删
   类别（tag 仅限 `[a-zA-Z0-9_-]`，模型经 `<meme:tag>` 引用）。
2. 在各类别目录投放图片。
3. config.json 打开开关（重启生效）：

```json
"meme_enabled": true,
"memes_dir": ""
```

`memes_dir` 留空 = 仓库根的 `memes/`（部署机即 `/opt/isla/memes`）；
manifest.json 改动保存即生效（mtime 缓存自动重载，无需重启）。

## 出站行为概览（详见 NOTES/agent-core-assumptions.md night25 小节）

- telegram：sendPhoto multipart 上传本地文件，失败降级纯文本；
- qq（NapCat/OneBot v11）：文本尾接 `[CQ:image,file=file://{绝对路径}]`，
  要求 NapCat 与 Isla 同机或共享卷可达；
- qqbot（官方 C2C）：降级纯文本（RichMedia 需公网可达 URL，挂账）；
- cli：打印一行 `[表情:{tag}]` 提示后忽略；web：忽略（历史回放不受
  影响——media 不入库）。

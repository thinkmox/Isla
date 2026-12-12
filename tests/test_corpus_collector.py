"""离线单元测试：tools/corpus_collector.py 的清洗、分型、各平台解析与抽样逻辑。"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tools import corpus_collector as cc


def test_clean_and_filter_comment():
    raw = "回复 @路人甲 : <b>这设计居然能把功耗压到 15W，我还以为至少得 40W 起步[doge]</b> https://example.com"
    cleaned = cc.clean_comment(raw)
    assert cleaned == "这设计居然能把功耗压到 15W，我还以为至少得 40W 起步"
    assert cc.is_good_candidate(cleaned)

    # 过短、广告、脏话、总结腔均被过滤
    assert not cc.is_good_candidate("哈哈哈哈确实")
    assert not cc.is_good_candidate("蹲一个链接，顺便大家互粉一下，主页有惊喜福利哦真的不错")
    assert not cc.is_good_candidate("这篇文章主要介绍了今年大模型推理优化的三个核心方向和趋势")


def test_classify_comment_categories():
    cat_q, _ = cc.classify_comment("你们升级新系统之后续航真的变好了吗？我这边待机一晚掉电还是挺明显的")
    assert cat_q == "specific_question"

    cat_s, _ = cc.classify_comment("不过前提是得有足够稳定的供电，不然这方案在老小区里未必跑得起来")
    assert cat_s == "skeptical_poke"

    cat_r, _ = cc.classify_comment("笑死，花三千多买个智能水杯还要充会员才能看水温，这也太离谱了吧！")
    assert cat_r == "short_rant"

    cat_c, _ = cc.classify_comment("这事让我想起以前公司换打卡系统，每次折腾半天最后大家还是回归手工表")
    assert cat_c == "casual_connect"

    cat_f, _ = cc.classify_comment("其实是因为冬天锂电池内阻变大，底层电压掉得快，实测预热十分钟就能好很多")
    assert cat_f == "dry_fact"


def test_bilibili_parsers_and_risk_abort():
    popular = {
        "code": 0,
        "data": {
            "list": [
                {"aid": 1001, "bvid": "BV1xx411c7mD", "title": "测试视频标题"},
            ]
        },
    }
    posts = cc.parse_bilibili_popular(popular)
    assert len(posts) == 1
    assert posts[0]["aid"] == 1001
    assert posts[0]["url"].endswith("BV1xx411c7mD")

    replies = {
        "code": 0,
        "data": {
            "hots": [
                {"rpid": 1, "like": 320, "content": {"message": "居然还能这么拆解，难怪之前怎么调参数都不对劲，长见识了"}},
            ],
            "replies": [
                {"rpid": 1, "like": 320, "content": {"message": "重复 rpid 应该被去重"}},
                {"rpid": 2, "like": 45, "content": {"message": "你们平时用这套工具的时候会遇到内存占用暴涨的情况吗？"}},
            ],
        },
    }
    parsed = cc.parse_bilibili_replies(replies, topic_hint="测试", source_url="https://b23.tv/1")
    assert len(parsed) == 2
    assert parsed[0].likes == 320

    with pytest.raises(cc.RiskControlAbort):
        cc.parse_bilibili_replies({"code": -412, "message": "风控拦截"})


def test_zhihu_hupu_tieba_parsers():
    # 知乎热榜 & 评论
    hot = {"data": [{"target": {"id": 999, "title": "知乎热榜测试问题", "excerpt": "短摘录内容测试"}}]}
    qs = cc.parse_zhihu_hotlist_questions(hot)
    assert qs[0]["qid"] == "999"
    comments = cc.parse_zhihu_comments(
        {"data": [{"content": "其实业内一般都是按季度结算，真到执行层面未必有账面上看着那么顺", "vote_count": 88}]},
        topic_hint=qs[0]["title"],
    )
    assert len(comments) == 1 and comments[0].platform == "zhihu"

    # 虎扑 __NEXT_DATA__ 解析
    next_json = json.dumps({
        "props": {
            "pageProps": {
                "lightReplies": [
                    {"content": "好家伙，这价格都能直接买台二手中端机了，居然还有人排队抢", "lightCount": 512}
                ]
            }
        }
    })
    hupu_html = f'<html><script id="__NEXT_DATA__">{next_json}</script></html>'
    hupu_res = cc.parse_hupu_thread_replies(hupu_html, topic_hint="步行街热帖")
    assert len(hupu_res) == 1 and hupu_res[0].likes == 512

    # 虎扑 HTML fallback 解析（跳过 quote-thread + 双份正文去重 + 提取亮了赞数）
    hupu_dom = (
        '<div class="post-reply-list-content">'
        '<div class="quote-thread"><div class="thread-content-detail">被引用的旧话应该跳过</div></div>'
        '<div class="thread-content-detail"><p>买之前看着参数挺香，真到手用两周还是吃灰</p></div>'
        '<div class="thread-content-detail"><p>买之前看着参数挺香，真到手用两周还是吃灰</p></div>'
        '<div class="todo-list"><span>亮了(258)</span></div>'
        '</div>'
    )
    hupu_dom_res = cc.parse_hupu_thread_replies(hupu_dom, topic_hint="步行街热帖")
    assert len(hupu_dom_res) == 1
    assert hupu_dom_res[0].text == "买之前看着参数挺香，真到手用两周还是吃灰"
    assert hupu_dom_res[0].likes == 258

    # 贴吧解析 + 安全验证触发中断
    tieba_html = (
        '<div class="d_post_content">一楼主贴略过</div>'
        '<div class="d_post_content">我身边好几个朋友都踩过这个坑，买之前看着参数挺香，用两周就吃灰</div>'
    )
    tb_res = cc.parse_tieba_posts(tieba_html, topic_hint="数码吧")
    assert len(tb_res) == 1 and tb_res[0].platform == "tieba"

    with pytest.raises(cc.RiskControlAbort):
        cc.parse_tieba_posts("<html><title>百度安全验证</title></html>")


def test_curate_merge_and_sample(tmp_path: Path):
    raws = [
        cc.RawComment(text="你们平时通勤路上都听播客还是直接刷短视频啊？我最近听播客老走神", platform="bilibili", likes=120),
        cc.RawComment(text="有没有用过这款降噪耳机的朋友说下，戴两小时以上会不会夹头难受啊？", platform="zhihu", likes=90),
        cc.RawComment(text="不过这方案的前提是家里路由器得支持双频合一，老设备未必吃得消", platform="hupu", likes=210),
        cc.RawComment(text="笑死，折腾半天升级了个寂寞，最常用的快捷开关反而被藏到三级菜单里了！", platform="tieba", likes=60),
        cc.RawComment(text="这事让我想起前两年买的那台咖啡机，刚买回来天天折腾，现在纯当摆件", platform="xhs", likes=150),
    ]
    corpus = cc.curate_corpus(raws, per_category=2)
    assert corpus["total_examples"] == 5

    # 验证跨分类抽样与渲染
    picked = cc.sample_style_examples(corpus, k=2, rng=random.Random(42))
    assert len(picked) == 2
    assert picked[0]["category"] != picked[1]["category"]

    block = cc.format_fewshot_block(picked)
    assert "绝不要借用里面的具体话题" in block
    assert picked[0]["text"] in block

    # 验证本地导入 txt
    txt = tmp_path / "manual.txt"
    txt.write_text("# 注释行\n居然连售后维修点都跟着一起缩水了，买的时候销售可不是这么说的\n", encoding="utf-8")
    loaded = cc.load_comments_from_file(txt, default_platform="xhs")
    assert len(loaded) == 1 and loaded[0].platform == "xhs"


def test_staging_review_and_workbench_state(tmp_path: Path):
    from tools.corpus_workbench import WorkbenchState

    corpus_path = tmp_path / "corpus.json"
    state = WorkbenchState(corpus_path=corpus_path)

    # 1. 粘贴导入进入待初筛池
    res = state.import_text(
        raw_text=(
            "居然连售后维修点都跟着一起缩水了，买的时候销售可不是这么说的\n"
            "你们平时通勤路上都听播客还是直接刷短视频啊？我最近听播客老走神\n"
        ),
        platform="xhs",
        topic="售后体验",
    )
    assert res["ok"] and res["added"] == 2 and res["staging_count"] == 2

    snap = state.get_snapshot()
    staging = snap["corpus"]["staging"]
    assert len(staging) == 2

    # 2. 第一条改分类并通过入库，第二条淘汰
    first_id = staging[0]["id"]
    second_id = staging[1]["id"]
    r1 = state.review({"id": first_id, "decision": "approve", "category": "short_rant"})
    assert r1["ok"] and r1["total_examples"] == 1 and r1["staging_count"] == 1

    r2 = state.review({"id": second_id, "decision": "reject"})
    assert r2["ok"] and r2["total_examples"] == 1 and r2["staging_count"] == 0

    # 3. 再次导入被淘汰的那条，应被指纹记忆自动跳过
    res_dup = state.import_text(raw_text=staging[1]["text"], platform="xhs")
    assert res_dup["added"] == 0

    # 4. 抽样预览正常返回
    preview = state.sample_preview(k=2)
    assert preview["ok"] and len(preview["examples"]) == 1
    assert "绝不要借用里面的具体话题" in preview["rendered"]


def test_bilibili_and_zhihu_search_parsers():
    bili_search = {
        "code": 0,
        "data": {
            "result": [
                {"aid": 2024, "bvid": "BV1test12345", "title": "<em class=\"keyword\">咖啡机</em>拆解实测"},
            ]
        },
    }
    res = cc.parse_bilibili_search(bili_search)
    assert len(res) == 1 and res[0]["title"] == "咖啡机拆解实测"

    zhihu_search = {
        "data": [
            {"object": {"type": "search_result_answer", "id": "889900", "title": "<em>降噪耳机</em>怎么选？"}},
            {"object": {"type": "search_result_question", "id": "112233", "title": "跳过问题本体"}},
        ]
    }
    z_res = cc.parse_zhihu_search_answers(zhihu_search)
    assert len(z_res) == 1 and z_res[0]["answer_id"] == "889900" and z_res[0]["title"] == "降噪耳机怎么选？"


def test_workbench_auth_cookie_lifecycle(tmp_path: Path):
    from tools.corpus_workbench import WorkbenchState, sanitize_cookie_input

    assert sanitize_cookie_input('Cookie: "z_c0=abc; d_c0=def"\n') == "z_c0=abc; d_c0=def"

    profile_root = tmp_path / "profile"
    state = WorkbenchState(corpus_path=tmp_path / "corpus.json", profile_root=profile_root)

    # 1. 非法 Cookie 拒绝
    bad = state.save_cookie(platform="zhihu", raw_cookie="invalid_cookie_without_equals")
    assert not bad["ok"]

    # 2. 合法 Cookie 保存（返回中绝不回显凭据）
    secret = "z_c0=SUPER_SECRET_TOKEN; d_c0=ANOTHER_SECRET"
    saved = state.save_cookie(platform="zhihu", raw_cookie=f"cookie: {secret}")
    assert saved["ok"]
    assert saved["auth_status"]["zhihu"]["logged_in"] is True
    assert "SUPER_SECRET_TOKEN" not in json.dumps(saved, ensure_ascii=False)

    # 3. 离线模拟连通性测试
    def fake_fetcher(url: str, *, headers=None, timeout=15.0) -> bytes:
        assert "SUPER_SECRET_TOKEN" in (headers or {}).get("Cookie", "")
        return json.dumps({"id": "user_123"}).encode("utf-8")

    tested = state.test_auth(platform="zhihu", fetcher=fake_fetcher)
    assert tested["ok"] and tested["logged_in"] is True

    # 4. 清除登录态
    cleared = state.clear_cookie(platform="zhihu")
    assert cleared["ok"] and cleared["auth_status"]["zhihu"]["logged_in"] is False



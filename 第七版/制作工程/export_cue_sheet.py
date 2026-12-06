"""Export the dispatcher's exact frame boundaries as a review cue sheet."""
from pathlib import Path

from film6 import BEATS, FPS, REPORT_TIMES

DESTINATION = Path(__file__).resolve().parent.parent / '逐条战报分镜.md'
# Match the actual bulletin on days with two or three dispatches.
HIGHLIGHTS = (
    ('乌克兰 · 匈方限制乌日霍罗德口岸通行', '1977.06.27', '乌日霍罗德', 'hungarian-crossing'),
    ('乌克兰 · 基辅宣布德占区解放', '1977.07.19', '德占区全部解放', 'german-districts'),
    ('乌克兰 · 按实际管辖范围加盟', '1977.10.02', '以现辖地区', 'ukrainian-accession'),
    ('乌罗 · 商港使用权谈判', '1977.10.16', '罗方开谈', 'odesa-talks'),
    ('乌罗 · 签署敖德萨协定', '1977.11.01', '敖德萨协定', 'odesa-signature'),
    ('乌罗 · 罗管乌属地区移交', '1977.11.15', '罗方移交敖德萨', 'odesa-transfer'),
    ('波兰 · 撤出上西里西亚临时军占区', '1977.09.23', '撤出卡托维兹','silesia-withdrawal'),
    ('波兰 · 接管总督府东北议定各县', '1977.09.23', '东北议定各县','polish-handover'),
    ('白俄罗斯 · 东部两城接防', '1977.10.04', '先接防东部', 'belarus-east'),
    ('白俄罗斯 · 全境解放', '1977.10.06', '全境解放', 'belarus-handover'),
    ('高加索 · 德国签署全辖移交协议', '1977.09.18', '高加索专员辖区全境', 'caucasus-accord'),
    ('高加索 · 第比利斯成立交接委员会', '1977.09.23', '交接委员会', 'caucasus-commission'),
    ('高加索 · 全辖移交苏联民政', '1977.10.04', '原高加索专员辖区全境', 'caucasus-handover'),
    ('大西洋 · 美加编队抵达爱尔兰以西', '1977.02.12', '「企业」号', 'rockall'),
    ('西欧 · 英国拒绝军舰访港', '1977.02.23', '克莱德', 'clyde'),
    ('大西洋 · 巡洋舰加入编队', '1977.06.12', '「加利福尼亚」', 'cruiser'),
    ('大西洋 · 第二支航母编队到场', '1977.08.26', '「尼米兹」', 'nimitz'),
    ('西欧 · 戈尔韦澄清扣船传闻', '1977.08.27', '船员平安', 'galway'),
    ('大西洋 · 德巡洋舰撤离', '1977.08.28', '巡洋舰撤出', 'separation'),
    ('西欧 · 伊比利亚北上货班复航', '1977.09.09', '北上货班', 'coruna'),
    ('大西洋 · OFN 结束临时巡航', '1977.10.06', '巡航', 'end-patrol'),
    ('南线 · 新罗西斯克近郊登陆', '1977.07.13', '近郊登陆', 'landing'),
    ('南线 · 新罗西斯克港市易手', '1977.07.19', '港市易手', 'harbour'),
    ('南线 · 库班内陆与登陆区会合', '1977.08.12', '登陆区接通', 'junction'),
    ('北线 · 塔林易手', '1977.06.20', '撤出塔林', 'tallinn'),
    ('北线 · 里加易手', '1977.07.03', '进入里加', 'riga'),
    ('中线 · 祖布佐夫解围', '1976.09.04', '守军会合', 'zubtsov'),
    ('中线 · 波兰接收华沙', '1977.07.25', '华沙', 'warsaw'),
)


def timecode(frame):
    milliseconds = (frame * 1000 + FPS // 2) // FPS
    minutes, remainder = divmod(milliseconds, 60_000)
    return f'{minutes:02}:{remainder // 1000:02}.{remainder % 1000:03}'


def export(path=DESTINATION):
    rows = []
    for beat in BEATS:
        edges = (*REPORT_TIMES[beat.date], beat.end)
        rows.extend(zip([beat.date] * len(beat.reports), edges[:-1], edges[1:], beat.reports, strict=True))
    assert all(start < end for _, start, end, _ in rows)
    assert all(a[2] == b[1] for a, b in zip(rows, rows[1:]))
    lines = [
        '# 《伏尔加回声》逐条战报分镜', '',
        f'共 {len(rows)} 条电讯，放映时长 {timecode(rows[-1][2])}。每秒 {FPS} 帧，时间取到最接近的毫秒。'
        '起点为电讯上屏的第一帧，终点为下一条电讯开始或全片结束的时刻。', '',
        '## 重点镜头', '', '| 战况 | 放映起止 | 剧情日期 |', '| --- | --- | --- |',
    ]
    anchors = {}
    for label, day, phrase, anchor in HIGHLIGHTS:
        (row,) = [r for r in rows if r[0] == day and phrase in r[3]]
        _, start, end, _ = row
        anchors[start] = f'<a id="{anchor}"></a>'
        lines.append(f'| [{label}](#{anchor}) | {timecode(start)}–{timecode(end)} | {day} |')
    last_year = None
    for day, start, end, body in rows:
        if day[:4] != last_year:
            last_year = day[:4]
            lines.extend(('', f'## {last_year} 年', '', '| 放映起止 | 剧情日期 | 上屏战报 |', '| --- | --- | --- |'))
        lines.append(f'| {anchors.get(start, "")}{timecode(start)}–{timecode(end)} | {day} | {body} |')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return len(rows)


if __name__ == '__main__':
    print(f'{export()} 条 · {DESTINATION}')

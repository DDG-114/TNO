"""Date-anchored front transitions for the approved map chronology."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

from eastmap import CITIES


FIELD_DATES = frozenset((
    '1975.07.19', '1975.08.02', '1975.08.23', '1975.09.10', '1975.10.03',
    '1975.10.14', '1975.10.24', '1975.11.03', '1975.11.07', '1975.11.18',
    '1975.11.26', '1975.12.08', '1975.12.22', '1976.05.25', '1976.06.02',
    '1976.06.10', '1976.06.17', '1976.07.10', '1976.07.27', '1976.08.08', '1976.08.16', '1976.08.25',
    '1976.09.04', '1976.09.19', '1976.10.07', '1976.11.03', '1976.12.04', '1976.10.24', '1976.11.20', '1976.12.22',
    '1977.01.22', '1977.02.03', '1977.02.16', '1977.02.27', '1977.03.18', '1977.03.28',
    '1977.04.24', '1977.05.02', '1977.05.21', '1977.06.07', '1977.06.14', '1977.06.20',
    '1977.07.03', '1977.07.08', '1977.07.19', '1977.07.25', '1977.08.02', '1977.08.12', '1977.08.16', '1977.08.21', '1977.08.24', '1977.08.29',
))

# These bulletins mark the end of an explicit standstill in the screenplay.
RESUME = {
    '1976.05.25': '1976.05.12',
    '1976.08.08': '1976.08.02',
    '1977.01.22': '1977.01.10',
}


@dataclass(frozen=True)
class CampaignClock:
    frames: tuple[int, ...]
    days: tuple[int, ...]

    def day(self, frame):
        i = bisect_right(self.frames, frame) - 1
        if i < 0:
            return float(self.days[0])
        if i + 1 == len(self.frames):
            return float(self.days[-1])
        elapsed = (frame - self.frames[i]) / (self.frames[i + 1] - self.frames[i])
        return self.days[i] + elapsed * (self.days[i + 1] - self.days[i])


def campaign_clock(beats, report_times):
    knots = []
    for beat in beats:
        day = date.fromisoformat(beat.date.replace('.', '-')).toordinal()
        knots.append((beat.start, day))
        if len(beat.reports) > 1:
            # The viewer stays on this dateline for every bulletin. Give each cue
            # a distinct fraction of that day so parallel map tracks can settle
            # precisely on their own report within the same date.
            last_report = report_times[beat.date][-1]
            knots.append((last_report, day + .45))
    frames, days = zip(*knots)
    return CampaignClock(frames, days)


@dataclass(frozen=True)
class Motion:
    source: str
    target: str
    start: int
    end: int

    clock: CampaignClock | None = None

    def progress(self, frame: int) -> float:
        if frame <= self.start:
            return 0.
        if frame >= self.end:
            return 1.
        if self.clock:
            first, last = self.clock.day(self.start), self.clock.day(self.end)
            if last > first:
                u = (self.clock.day(frame) - first) / (last - first)
            else:
                u = (frame - self.start) / (self.end - self.start)
        else:
            u = (frame - self.start) / (self.end - self.start)
        # The middle 70 percent plays at nearly constant speed. Short easing at
        # either end keeps successive phase locks from looking abrupt.
        return u * .82 + (u * u * (3 - 2 * u)) * .18


def plan(beats, control_dates: set[str], fps: int, clock: CampaignClock, cues) -> tuple[Motion, ...]:
    offsets = {beat.date: beat.start for beat in beats}
    previous = beats[0]
    windows = []
    lead_end = 0
    for beat in beats[1:]:
        if beat.date in FIELD_DATES:
            if beat.date == '1975.07.19':
                # The first advance starts with its dispatch, after the declaration.
                lead_end = beat.start + 4 * fps
                windows.append(Motion(previous.date, beat.date, beat.start, lead_end))
            else:
                start = max(previous.start, lead_end)
                if beat.date in RESUME:
                    start = max(start, offsets[RESUME[beat.date]])
                end = cues[beat.date]
                if start < end:
                    windows.append(Motion(previous.date, beat.date, start, end, clock))
                    lead_end = end
        if beat.date in control_dates:
            previous = beat
    return tuple(windows)


def city_pixel(atlas, city: str) -> tuple[int, int]:
    _, lon, lat, *_ = CITIES[city]
    return tuple(map(round, atlas.project(lon, lat)))


def owner_at(atlas, motion: Motion, progress: float):
    return atlas.control(motion.target, progress, motion.source)


def plan_peripheral(beats, dates, fps, opening_fraction, clock: CampaignClock, cues) -> tuple[Motion, ...]:
    """Create a dated movement track independent of the central campaign."""
    markers = {beat.date: beat for beat in beats}
    first = markers[dates[0]]
    launch = first.start + round((first.end - first.start) * opening_fraction)
    stages = [Motion('1975.07.14', first.date, launch, min(first.end, launch + 4 * fps))]
    for source, target in zip(dates, dates[1:]):
        end = cues[target]
        # Advance throughout the intervening story days, including diplomatic cutaways.
        start = stages[-1].end
        stages.append(Motion(source, target, start, end, clock))
    return tuple(stages)

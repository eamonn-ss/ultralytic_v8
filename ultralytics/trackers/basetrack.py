# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Module defines the base classes and structures for object tracking in YOLO."""

from collections import OrderedDict

import numpy as np


class TrackState:
    """
    枚举类（TrackState），用来描述目标跟踪（object tracking）过程中的不同状态。
    Enumeration class representing the possible states of an object being tracked.

    Attributes:
        New (int): State when the object is newly detected.
        Tracked (int): State when the object is successfully tracked in subsequent frames.
        Lost (int): State when the object is no longer tracked.
        Removed (int): State when the object is removed from tracking.

    Examples:
        >>> state = TrackState.New
        >>> if state == TrackState.New:
        >>>     print("Object is newly detected.")
    """

    New = 0 # 新检测到的目标，还没有经过跟踪。
    Tracked = 1 # 正常跟踪中的目标，在后续帧中可以持续检测到。
    Lost = 2 # 跟丢了，即在某一帧后没有再检测到目标。
    Removed = 3 # 彻底移除了，比如丢失太久或者人为删除，不再尝试跟踪。


class BaseTrack:
    """
    Base class for object tracking, providing foundational attributes and methods.

    Attributes:
        _count (int): Class-level counter for unique track IDs.类变量，全局计数器，用于生成唯一 ID。
        track_id (int): Unique identifier for the track.当前目标的唯一标识符。
        is_activated (bool): Flag indicating whether the track is currently active.	是否为活跃轨迹（被匹配上）。
        state (TrackState): Current state of the track.	当前轨迹的状态（如 New, Tracked, Lost, Removed）。
        history (OrderedDict): Ordered history of the track's states.存储轨迹的历史信息（例如框、得分等随时间变化的值）。
        features (List): List of features extracted from the object for tracking.存储该目标在多帧图像中提取的特征（用于 re-ID）。
        curr_feature (Any): The current feature of the object being tracked.当前帧的特征向量。
        score (float): The confidence score of the tracking.目标检测置信度。
        start_frame (int): The frame number where tracking started.该目标第一次被检测到的帧号。
        frame_id (int): The most recent frame ID processed by the track.当前处理到的帧编号。
        time_since_update (int): Frames passed since the last update.距离上次更新已过的帧数。
        location (Tuple): The location of the object in the context of multi-camera tracking.用于多摄像头追踪中定位的 (x, y)，初始化为无穷大。

    Methods:
        end_frame: Returns the ID of the last frame where the object was tracked.返回当前轨迹的“最后更新时间”帧号，常用于判断轨迹活跃性或结束时间。
        next_id: Increments and returns the next global track ID.分配一个新的 track_id，用于给每个对象生成唯一 ID。是一个静态方法，作用于类本身。
        activate: Abstract method to activate the track. 初始化轨迹，如首次检测到物体。
        predict: Abstract method to predict the next state of the track.用模型（如卡尔曼滤波）预测下一帧位置。
        update: Abstract method to update the track with new data.根据检测结果更新轨迹（如位置、特征等）。
        mark_lost: Marks the track as lost.将目标标记为“丢失”状态。
        mark_removed: Marks the track as removed.将目标标记为“已移除”，通常是长期丢失后。
        reset_id: Resets the global track ID counter.重置 ID 计数器，常用于重跑一个新的视频序列。

    Examples:
        Initialize a new track and mark it as lost:
        >>> track = BaseTrack()
        >>> track.mark_lost()
        >>> print(track.state)  # Output: 2 (TrackState.Lost)
    """

    _count = 0

    def __init__(self):
        """
        Initializes a new track with a unique ID and foundational tracking attributes.

        Examples:
            Initialize a new track
            >>> track = BaseTrack()
            >>> print(track.track_id)
            0
        """
        self.track_id = 0 # 初始为 0，后续会通过 next_id() 分配一个唯一 ID。
        self.is_activated = False # 标志位，表示该轨迹是否已被激活（即是否有明确的检测结果与之关联）。
        self.state = TrackState.New # 初始状态为 New，表示是新检测的轨迹。后续可能变成 Tracked、Lost、Removed。
        self.history = OrderedDict() # 用来记录轨迹在每一帧的位置、得分或其他信息，OrderedDict 保证顺序。
        self.features = [] # 存储每一帧提取的外观特征（如 Re-ID 特征向量），用于后续匹配。
        self.curr_feature = None # 当前帧的特征向量，可用于最近一次匹配。
        self.score = 0 # 当前轨迹的检测置信度（由检测器提供），用于判断是否保留该轨迹。
        self.start_frame = 0 # 该轨迹首次被检测到的帧 ID。
        self.frame_id = 0 # 当前更新到的最新帧号。
        self.time_since_update = 0 # 如果该轨迹没有被检测器匹配上，会不断增加；常用于判断是否“丢失”轨迹。
        self.location = (np.inf, np.inf) # 多摄像头系统中，可能记录的是该目标在世界坐标系或相机坐标系下的位置，初始化为无穷大（未知）。

    @property
    def end_frame(self):
        """Returns the ID of the most recent frame where the object was tracked."""
        return self.frame_id

    @staticmethod
    def next_id():
        """Increment and return the next unique global track ID for object tracking."""
        BaseTrack._count += 1
        return BaseTrack._count

    def activate(self, *args):
        """Activates the track with provided arguments, initializing necessary attributes for tracking."""
        raise NotImplementedError

    def predict(self):
        """Predicts the next state of the track based on the current state and tracking model."""
        raise NotImplementedError

    def update(self, *args, **kwargs):
        """Updates the track with new observations and data, modifying its state and attributes accordingly."""
        raise NotImplementedError

    def mark_lost(self):
        """Marks the track as lost by updating its state to TrackState.Lost."""
        self.state = TrackState.Lost

    def mark_removed(self):
        """Marks the track as removed by setting its state to TrackState.Removed."""
        self.state = TrackState.Removed

    @staticmethod
    def reset_id():
        """Reset the global track ID counter to its initial value."""
        BaseTrack._count = 0

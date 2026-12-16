#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 15 20:55:03 2025

@author: xpji
"""
import xarray as xr
import numpy as np
from joblib import Parallel, delayed
from typing import Optional, List, Tuple
from scipy.signal import butter, filtfilt
import os
import time


def butter_lowpass_filter(data: np.ndarray, cutoff_freq: float, fs: float, order: int = 4) -> np.ndarray:
    """
    应用 Butterworth 低通滤波器，滤除高于截止频率的信号成分。
    
    Parameters
    ----------
    data : np.ndarray
        一维时间序列数据。
    cutoff_freq : float
        截止频率 (Hz)。例如 1/10 表示滤除周期小于 10 天的信号。
    fs : float
        采样频率 (Hz)。例如逐日数据为 1。
    order : int, optional
        滤波器阶数，默认值为 4。
    
    Returns
    -------
    np.ndarray
        滤波后的时间序列。
    """
    nyq = 0.5 * fs  # 奈奎斯特频率
    normalized_cut = cutoff_freq / nyq
    b, a = butter(order, normalized_cut, btype='lowpass')
    return filtfilt(b, a, data)


def remove_10d_from_daily_data(data: np.ndarray, fs: float = 1.0, cutoff: float = 1/10, order: int = 4) -> np.ndarray:
    """
    对三维数组 (time, lat, lon) 应用低通滤波，滤除周期小于10天的信号。
    
    Parameters
    ----------
    data : np.ndarray
        三维数组 (time, lat, lon)。
    fs : float
        采样频率 (默认 1/day)。
    cutoff : float
        截止频率，默认 1/10。
    order : int
        Butterworth滤波器阶数。
    
    Returns
    -------
    np.ndarray
        滤波后的三维数组。
    """
    nt, nlat, nlon = data.shape
    filtered = np.empty_like(data)
    for i in range(nlat):
        for j in range(nlon):
            filtered[:, i, j] = butter_lowpass_filter(data[:, i, j], cutoff_freq=cutoff, fs=fs, order=order)
    return filtered


def remove_clm(data: xr.DataArray, fs: float = 1.0, cutoff: float = 1/10, order: int = 4) -> xr.DataArray:
    """
    去除季节循环气候态并对异常进行低通滤波，提取长于10天的信号分量。

    Parameters
    ----------
    data : xr.DataArray
        输入的三维逐日数据，需包含 'time', 'lat', 'lon' 三个维度。
    fs : float
        采样频率，默认每日为 1。
    cutoff : float
        截止频率，默认周期为 10 天。
    order : int
        Butterworth 滤波器阶数。

    Returns
    -------
    xr.DataArray
        滤波后的异常数据（时间序列滤除了 10 天以下信号）。
    """
    if not isinstance(data, xr.DataArray):
        raise TypeError("输入数据必须是 xarray.DataArray 类型")
    if 'time' not in data.dims:
        raise ValueError("输入数据必须包含 'time' 维度")

    # 去除气候态（季节循环）
    climatology = data.mean('time')
    anomalies = data - climatology

    # 低通滤波（保留10天以上周期）
    # filtered_data = remove_10d_from_daily_data(anomalies.values, fs=fs, cutoff=cutoff, order=order)

    return xr.DataArray(
        data=anomalies,
        dims=data.dims,
        coords=data.coords,
        attrs=data.attrs,
        name='lowpass_filtered_anomaly'
    )


def find_local_extrema(V: np.ndarray) -> np.ndarray:
    """
    查找二维时序数据中的局部最大值和最小值点。
    
    参数:
    ----------
    V : np.ndarray
        输入二维数组，形状为 [time, lon]

    返回:
    ----------
    np.ndarray
        与输入同形状的数组，其中：
        - 1 表示局部最小值
        - -1 表示局部最大值
        - np.nan 表示其他位置
    """
    nt, nlon = V.shape
    local_min_max_id = np.full((nt, nlon), np.nan, dtype=np.float32)

    prev = V[:-2, :]
    curr = V[1:-1, :]
    next_ = V[2:, :]

    is_local_min = (curr <= prev) & (curr <= next_)
    is_local_max = (curr >= prev) & (curr >= next_)

    local_min_max_id[1:-1, :] = np.where(is_local_min, 1, local_min_max_id[1:-1, :])
    local_min_max_id[1:-1, :] = np.where(is_local_max, -1, local_min_max_id[1:-1, :])

    return local_min_max_id


def process_single_longitude(
    ilon: int,
    V: np.ndarray,
    local_min_max_id: Optional[np.ndarray],
    V_std: float,
    Nstd: float
) -> np.ndarray:
    """
    处理某个经度的时间序列:每个半周期(相邻两个过零点之间)取 |V| 最大的点为峰值,
    若 |峰值| >= V_std * Nstd,则整个半周期都赋这个峰值(Chien 的 calculate_KW_phase 第 2 步)。

    与 Chien 原代码的区别(2026-12-16 修正):原代码把"下一个局部极值"也当作影响范围的边界,
    半周期内有次级起伏(例如正值区里的小谷)时:强的小谷被当成新的峰值,|V| > |V_peak|,arcsin 得到 NaN;
    弱的小谷虽不算峰值,也会截断主峰的影响范围,小谷之后的部分没有位相(NaN)。
    (CNTL 3 小时 Kelvin 滤波降水、4°N:约 6 % 的样本因此缺位相,9 % 的样本位相改变。)
    只有一个极值的半周期,结果与原代码完全相同。
    序列开头/结尾不完整的半周期只从峰值向内赋值(与原代码相同)。

    参数:
    ----------
    ilon : int
        经度索引。
    V : np.ndarray
        原始二维数据数组 [time, lon]。
    local_min_max_id : np.ndarray or None
        不再使用,保留以兼容旧的调用方式。
    V_std : float
        当前经度的标准差。
    Nstd : float
        显著性阈值,标准差倍数。

    返回:
    ----------
    np.ndarray
        一维 float64 数组 [time],每个时刻所属半周期的显著峰值,弱波或缺测为 NaN。
    """
    v = np.asarray(V[:, ilon], dtype=np.float64)
    nt = v.size
    V_peak_lon = np.full(nt, np.nan)

    zero_idx = np.flatnonzero(v[:-1] * v[1:] <= 0)      # 符号在 i 与 i+1 之间改变(与原代码相同)
    if zero_idx.size == 0:
        return V_peak_lon
    starts = np.r_[0, zero_idx + 1]
    ends = np.r_[zero_idx, nt - 1]                       # 含端点
    nseg = starts.size
    for k in range(nseg):
        i0, i1 = starts[k], ends[k]
        x = np.abs(v[i0:i1 + 1])
        if not np.any(np.isfinite(x)):
            continue
        ip = i0 + int(np.nanargmax(x))
        if x[ip - i0] < V_std * Nstd:
            continue
        lo = ip if k == 0 else i0                        # 开头不完整的半周期:只从峰值往后
        hi = ip if k == nseg - 1 else i1                 # 结尾不完整的半周期:只到峰值
        V_peak_lon[lo:hi + 1] = v[ip]

    return V_peak_lon


def optimize_peak_detection(
    V: np.ndarray,
    kelvin_ref: xr.DataArray,
    V_std,
    Nstd: float = 1.0,
    use_parallel: bool = True,
    n_jobs: int = -1
) -> Tuple[xr.DataArray, xr.DataArray]:
    """
    主函数：执行局部极值查找与显著峰值影响范围(半周期)分配

    参数:
        V (np.ndarray): 输入二维数组，形状为 [时间, 经度]，单位任意
        kelvin_ref (xr.DataArray): xarray 结构的参考数据，提供坐标与维度信息
        V_std (float 或 [经度] 数组): 输入数据的标准差（单位同V）;给数组时每个经度用自己的标准差
        Nstd (float, 可选): 判定显著性峰值的标准差倍数阈值，默认1
        use_parallel (bool, 可选): 是否使用并行处理（基于joblib），默认True
        n_jobs (int, 可选): 并行核数，-1为全部核心

    返回:
        V_peak_da (xr.DataArray): 峰值影响范围值分配结果(float64)，单位同V
        local_min_max_da (xr.DataArray): 局部极值标识结果，1为最小值，-1为最大值，非极值为NaN
    """
    nt, nlon = V.shape
    V_std = np.broadcast_to(np.asarray(V_std, dtype=np.float64), (nlon,))

    # Step 1: 查找局部极值(只作为输出,峰值分配不再依赖它)
    t0 = time.time()
    local_min_max_id = find_local_extrema(V)
    print(f"[√] 局部极值检测耗时: {time.time() - t0:.2f} 秒")

    local_min_max_da = xr.DataArray(
        data=local_min_max_id,
        dims=kelvin_ref.dims,
        coords=kelvin_ref.coords,
        name='local_extrema'
    )

    # Step 2: 每个经度上按半周期分配峰值
    t1 = time.time()
    if use_parallel:
        V_peak_cols = Parallel(n_jobs=n_jobs)(
            delayed(process_single_longitude)(ilon, V, None, V_std[ilon], Nstd)
            for ilon in range(nlon)
        )
        V_peak = np.column_stack(V_peak_cols)
    else:
        V_peak = np.full((nt, nlon), np.nan)
        for ilon in range(nlon):
            V_peak[:, ilon] = process_single_longitude(ilon, V, None, V_std[ilon], Nstd)
    print(f"[√] 峰值影响范围赋值耗时: {time.time() - t1:.2f} 秒")

    V_peak_da = xr.DataArray(
        data=V_peak,
        dims=kelvin_ref.dims,
        coords=kelvin_ref.coords,
        name='peak_influence'
    )

    return V_peak_da, local_min_max_da


def meridional_projection(
    inputdata: xr.DataArray,
    lat: np.ndarray,
    lat_0: float = 9.0,
    lat_tropics: float = 10.0,
    omega: int = 0
) -> xr.DataArray:
    """
    对输入变量进行纬向投影，使用高斯加权和可选的纬向窗口（omega）限制。

    Parameters
    ----------
    inputdata : xr.DataArray
        输入数据，维度为 (time, lat, lon)
    lat : np.ndarray
        纬度数组，与 inputdata.lat 对应
    lat_0 : float, default=9.0
        高斯加权中控制尺度的参数
    lat_tropics : float, default=10.0
        omega 限定热带范围
    omega : int, default=0
        如果为0，限制在 |lat| <= lat_tropics 内；如果为1，则相反

    Returns
    -------
    xr.DataArray
        纬向投影后的数据，维度为 (time, lon)

    Examples
    --------
    >>> kelvin_eq = meridional_projection(kelvin_data, lat)
    >>> print(kelvin_eq.shape)  # (time, lon)
    """
    KW_coef = np.exp(-(lat / (2 * lat_0)) ** 2)

    if omega == 0:
        omega_mask = np.where(np.abs(lat) > lat_tropics, 0, 1)
    else:
        omega_mask = np.where(np.abs(lat) > lat_tropics, 1, 0)

    KW_filt = KW_coef * omega_mask
    SUM = np.sum(KW_filt)

    V = inputdata
    if V.ndim != 3 or V.dims != ('time', 'lat', 'lon'):
        raise ValueError("inputdata 必须是 (time, lat, lon) 的 xarray.DataArray")

    nt, nlat, nlon = V.shape
    V_T = np.transpose(V.data, (0, 2, 1))  # shape: (time, lon, lat)

    if np.sum(np.isnan(V_T)) == 0:
        # 无缺失值
        V_projected = np.inner(V_T, KW_filt) / SUM  # shape: (time, lon)
    else:
        # 有缺失值
        KW_filt_large = np.tile(KW_filt, (nt, nlon, 1))  # shape: (nt, nlon, nlat)
        KW_filt_masked = np.ma.array(KW_filt_large, mask=np.isnan(V_T))
        Vsum = np.nansum(V_T * KW_filt_masked, axis=2)
        KWsum = np.nansum(KW_filt_masked, axis=2)
        V_projected = Vsum / KWsum

    # 构建输出 DataArray
    return xr.DataArray(
        data=V_projected,
        dims=("time", "lon"),
        coords={
            "time": inputdata.time,
            "lon": inputdata.lon
        },
        name="meridional_projection"
    )


def _after_peak(V: np.ndarray, V_peak: np.ndarray) -> np.ndarray:
    """
    [time, lon] 布尔数组:该时刻位于所属半周期的峰值之后(衰减段)。
    半周期 = V_peak 连续相同(且非 NaN)的一段;峰值时刻 = V == V_peak。
    """
    ok = np.isfinite(V_peak)
    is_pk = ok & (V == V_peak)
    new_run = ok.copy()
    new_run[1:] &= ~(ok[:-1] & (V_peak[1:] == V_peak[:-1]))    # 半周期的第一个时刻
    c = np.cumsum(is_pk, axis=0)                                # 到当前时刻为止经过的峰值个数
    base = np.maximum.accumulate(np.where(new_run, c - is_pk, 0), axis=0)
    return ok & (c - base > 0) & ~is_pk


def calculate_kelvin_phase(
    kelvin_filtered: xr.DataArray,
    V_peak: xr.DataArray,
    correct_phase: bool = True
) -> xr.DataArray:
    """
    计算 Kelvin 波的相位(Chien 的 calculate_KW_phase 第 3 步)。

    phase = arcsin(V / |V_peak|),衰减段修正后取负号:
        +π/2 抑制峰值,0 由负转正过零,-π/2 增强峰值,±π 由正转负过零;位相随时间减小。

    与 Chien 原代码的区别(2026-12-16 修正):
      1. V 上升/下降段按"在半周期峰(谷)值之前/之后"判断,而不是按局部斜率,
         半周期内的次级起伏不会再让位相跳回上一段;单峰半周期结果相同。
      2. V / |V_peak| 截断到 [-1, 1],避免舍入误差使 arcsin 在峰值处得到 NaN。

    Parameters
    ----------
    kelvin_filtered : xr.DataArray
        滤波后的 Kelvin 波数据 (time, lon),须与 optimize_peak_detection 的输入是同一份数据
    V_peak : xr.DataArray
        optimize_peak_detection 返回的峰值数据 (time, lon)
    correct_phase : bool, default=True
        是否进行相位修正（增强/衰减）

    Returns
    -------
    xr.DataArray
        相位数据 (time, lon)，范围 [-π, π],弱波为 NaN

    Examples
    --------
    >>> phase = calculate_kelvin_phase(kelvin_eq, V_peak)
    >>> print(f"Phase range: [{phase.min().values:.2f}, {phase.max().values:.2f}]")
    """
    V = np.asarray(kelvin_filtered.data, dtype=np.float64)
    Vp = np.asarray(V_peak.data, dtype=np.float64)

    with np.errstate(invalid='ignore', divide='ignore'):
        phase = np.arcsin(np.clip(V / np.abs(Vp), -1.0, 1.0))
    phase = np.where(np.isfinite(Vp), phase, np.nan)

    if correct_phase:
        # V 随时间下降的一段(Chien 的 decaying):正半周期在峰值之后,负半周期在谷值之前
        after = _after_peak(V, Vp)
        fall = np.isfinite(Vp) & np.where(Vp > 0, after, ~after & (V != Vp))
        phase = np.where(fall & (Vp < 0), -np.pi - phase, phase)
        phase = np.where(fall & (Vp > 0), np.pi - phase, phase)
        phase = -phase

    return xr.DataArray(
        data=phase,
        dims=kelvin_filtered.dims,
        coords=kelvin_filtered.coords,
        name="kelvin_phase"
    )


def phase_composite(
    data: xr.DataArray,
    phase: xr.DataArray,
    n_bins: int = None,
    phase_range: Tuple[float, float] = (-np.pi, np.pi)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对数据进行相位合成分析。

    bin 中心为 phase_range[0] + k·dph(k = 0 .. n_bins-1),位相是周期的,
    -π 与 +π 是同一位相,落在同一个 bin(Chien 原代码把 ±π 分成首尾两个 bin)。
    画闭合曲线时把第一个 bin 接到 +π 即可。

    Parameters
    ----------
    data : xr.DataArray
        需要合成的数据,形状与 phase 相同
    phase : xr.DataArray
        相位数据
    n_bins : int, optional
        相位分 bin 数量,默认 16(dph = π/8,与 Chien 相同)
    phase_range : tuple, default=(-π, π)
        相位范围(一个完整周期)

    Returns
    -------
    phase_bin : np.ndarray
        相位bin中心值 [n_bins]
    composite_mean : np.ndarray
        各bin的平均值
    composite_count : np.ndarray
        各bin的样本数

    Examples
    --------
    >>> phase_bin, composite_mean, count = phase_composite(pr_data, phase)
    >>> plt.plot(phase_bin, composite_mean)
    """
    if n_bins is None:
        n_bins = 16
    period = phase_range[1] - phase_range[0]
    dph = period / n_bins
    phase_bin = phase_range[0] + dph * np.arange(n_bins)
    lo = phase_range[0] - dph / 2                                  # 第一个 bin 的下边界

    phase_flat = np.asarray(phase.values, dtype=np.float64).ravel()
    data_flat = np.asarray(data.values, dtype=np.float64).ravel()
    if phase_flat.size != data_flat.size:
        raise ValueError("data 与 phase 的形状必须相同")
    mask = np.isfinite(phase_flat) & np.isfinite(data_flat)

    ib = np.floor(((phase_flat[mask] - lo) % period) / dph).astype(np.int64)
    ib = np.clip(ib, 0, n_bins - 1)
    composite_count = np.bincount(ib, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        composite_mean = np.bincount(ib, weights=data_flat[mask], minlength=n_bins) / composite_count

    return phase_bin, composite_mean, composite_count


def lag_composite(
    data: xr.DataArray,
    phase: xr.DataArray,
    lon: np.ndarray,
    lon_ref: float = 180.0,
    nlag: int = 10,
    phase_threshold: float = -np.pi / 2,
    tolerance: float = 0.001
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对数据进行滞后合成分析。

    Parameters
    ----------
    data : xr.DataArray
        需要合成的数据 (time, lon)
    phase : xr.DataArray
        相位数据 (time, lon)
    lon : np.ndarray
        经度数组
    lon_ref : float, default=180.0
        参考经度
    nlag : int, default=10
        滞后步数
    phase_threshold : float, default=-π/2
        用于选择参考时刻的相位阈值
    tolerance : float, default=0.001
        相位匹配容差

    Returns
    -------
    tlag : np.ndarray
        滞后时间数组
    composite : np.ndarray
        合成数据 (2*nlag+1, nlon)
    it_max : np.ndarray
        参考时刻索引

    Examples
    --------
    >>> tlag, composite, _ = lag_composite(pr_data, phase, lon, lon_ref=180)
    >>> plt.contourf(lon, tlag, composite)
    """
    nt, nlon = data.shape

    # 找到参考经度
    ilon = np.argwhere(lon == lon_ref).squeeze()
    phase_ref = phase.data[:, ilon]

    # 找到满足相位条件的时刻
    it_max = np.argwhere(np.abs(phase_ref - phase_threshold) < tolerance).squeeze()
    it_max = np.where(((it_max <= nlag) | (it_max >= nt - nlag)), np.nan, it_max)
    it_max = np.delete(it_max, np.isnan(it_max) == 1)
    it_max = it_max.astype(dtype='int')

    # 初始化合成数组
    composite = np.full([2 * nlag + 1, nlon], np.nan)

    # lag=0
    composite[nlag, :] = np.nanmean(data.data[it_max, :], 0)

    # lag != 0
    for ilag in range(1, nlag + 1):
        composite[nlag - ilag, :] = np.nanmean(data.data[it_max - ilag, :], 0)
        composite[nlag + ilag, :] = np.nanmean(data.data[it_max + ilag, :], 0)

    tlag = np.arange(-nlag, nlag + 1, 1)

    return tlag, composite, it_max


def save_composite_to_netcdf(
    output_path: str,
    pr_ano_comp: np.ndarray,
    pr_kw_comp: np.ndarray,
    lon: np.ndarray,
    nlag: int,
):
    """
    Save Kelvin wave composite precipitation data to a NetCDF file.

    Parameters
    ----------
    output_path : str
        Full path to save the NetCDF file.
    pr_ano_comp : np.ndarray
        Precipitation anomaly composite, shape (2*nlag+1, nlon)
    pr_kw_comp : np.ndarray
        Kelvin wave filtered precipitation composite, shape (2*nlag+1, nlon)
    lon : np.ndarray
        Longitude array, shape (nlon,)
    nlag : int
        Lag window size (before/after maximum), total time dimension is 2*nlag+1
    """
    from netCDF4 import Dataset

    outdir = os.path.dirname(output_path)
    if outdir and not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)

    nlon = len(lon)
    ntlag = 2 * nlag + 1
    tlag = np.arange(-nlag, nlag + 1)
    lont, tlon = np.meshgrid(lon, tlag)

    with Dataset(output_path, 'w', format='NETCDF4') as nc:
        # Dimensions
        nc.createDimension('lon', nlon)
        nc.createDimension('tlag', ntlag)

        # Variables
        tlag_var = nc.createVariable('tlag', 'f4', ('tlag',))
        lon_var = nc.createVariable('lon', 'f4', ('lon',))

        prano_var = nc.createVariable('pr_ano_comp', 'f4', ('tlag', 'lon'))
        prkw_var = nc.createVariable('pr_kw_comp', 'f4', ('tlag', 'lon'))

        lont_var = nc.createVariable('lont', 'f4', ('tlag', 'lon'))
        tlon_var = nc.createVariable('tlon', 'f4', ('tlag', 'lon'))

        # Metadata
        tlag_var.standard_name = 'lag_time'
        tlag_var.units = 'lag (time steps from maximum)'

        lon_var.standard_name = 'longitude'
        lon_var.units = 'degrees_east'

        prano_var.units = 'mm/day'
        prano_var.long_name = 'Composite of precipitation anomaly (climatology removed)'

        prkw_var.units = 'mm/day'
        prkw_var.long_name = 'Composite of Kelvin-wave-filtered precipitation'

        lont_var.long_name = 'Longitude meshgrid for plotting'
        tlon_var.long_name = 'Time lag meshgrid for plotting'

        # Write
        tlag_var[:] = tlag
        lon_var[:] = lon

        prano_var[:, :] = pr_ano_comp
        prkw_var[:, :] = pr_kw_comp

        lont_var[:, :] = lont
        tlon_var[:, :] = tlon

    print(f"✅ NetCDF saved to: {output_path}")


def composite_kw_phase(
    kelvin: xr.DataArray,
    pr_ori: xr.DataArray,
    lon: np.ndarray,
    model_name: str,
    output_dir: str,
    lon_ref: float = 180.0,
    nlag: int = 10,
    Nstd: float = 1.0,
    debug_plot: bool = False,
):
    """
    Perform phase composite analysis for Kelvin-wave-filtered precipitation and save results.

    This function wraps existing helpers in this module: meridional_projection,
    remove_clm, optimize_peak_detection, calculate_kelvin_phase, phase_composite,
    lag_composite, and save_composite_to_netcdf.
    """
    import os
    from sklearn import linear_model

    lat = kelvin.lat.values

    # meridional projection
    kelvin_ref = meridional_projection(kelvin, lat)
    pr_ori_eq = meridional_projection(pr_ori, lat)

    # remove climatology / anomalies
    pr_ano = remove_clm(pr_ori)
    pr_ano_eq = meridional_projection(pr_ano, lat)

    # peak detection
    V = kelvin_ref.data
    V_std = np.nanstd(V)
    V_peak, _ = optimize_peak_detection(V, kelvin_ref, V_std, Nstd=Nstd)

    print('Std of variable:', V_std)

    # compute phase
    phase = calculate_kelvin_phase(kelvin_ref, V_peak)

    # phase composite
    phase_bin, pr_kw_phase_mean, counts = phase_composite(kelvin_ref, phase)

    # save simple phase result
    np.savez(
        os.path.join(output_dir, f'{model_name}_precip_kw_{lon_ref}.npz'),
        KW_filtered_pr=kelvin_ref,
        lon=lon,
        phase_bin=phase_bin,
        phase_correct=phase,
        pr_kw=pr_kw_phase_mean,
    )

    # lag composite
    tlag, pr_kw_comp, it_max = lag_composite(kelvin_ref, phase, lon, lon_ref=lon_ref, nlag=nlag)
    pr_ano_comp = np.full_like(pr_kw_comp, np.nan)
    # For anomaly composite we need pr_ano_eq
    if pr_ano_eq is not None:
        # align pr_ano_eq shape
        pr_ano_comp = np.full_like(pr_kw_comp, np.nan)
        # compute center composite
        if it_max.size > 0:
            pr_ano_comp[nlag, :] = np.nanmean(pr_ano_eq.data[it_max, :], axis=0)
            pr_kw_comp[nlag, :] = np.nanmean(pr_kw_comp[nlag, :]) if pr_kw_comp is not None else pr_kw_comp[nlag, :]

    # save netcdf composite
    out_nc = os.path.join(output_dir, f'{model_name}_kw_composite_lag_lon_prano_prkw_history_{lon_ref}.nc')
    save_composite_to_netcdf(out_nc, pr_ano_comp, pr_kw_comp, lon, nlag)

    # compute simple metrics: zonal wavenumber and frequency via lag regression on strong points
    if model_name != 'GPCP':
        pr_kw_plot = pr_kw_comp * 86400
    else:
        pr_kw_plot = pr_kw_comp

    # thresholding
    pr_strong = np.where(pr_kw_plot >= 1.5, pr_kw_plot, np.nan)
    istrong = np.argwhere(~np.isnan(pr_strong))
    if istrong.size == 0:
        print('No strong points found for regression')
        return

    itlag_strong = istrong[:, 0]
    ilon_strong = istrong[:, 1]

    # regression lon ~ tlag
    X = tlag[itlag_strong].reshape(-1, 1)
    y = lon[ilon_strong]
    regr = linear_model.LinearRegression()
    regr.fit(X, y)
    b1 = regr.coef_[0]
    Cp_ave = b1 * 111000.0 / (24 * 3600.0)

    np.savez(
        os.path.join(output_dir, f'{model_name}_kw_zwnum_freq_Cp_ave_from_precip_lag_regression_history_{lon_ref}.npz'),
        Cp_ave=Cp_ave,
    )

    # plotting (minimal)
    if debug_plot:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(phase_bin, pr_kw_phase_mean)
        plt.title(f'{model_name} KW phase composite')
        plt.show()


if __name__ == "__main__":
    print("Phase Analysis Module for Wave Tools")
    print("====================================")
    print("\nAvailable functions:")
    print("  - remove_clm: 去除季节循环气候态")
    print("  - optimize_peak_detection: 峰值检测")
    print("  - meridional_projection: 纬向投影")
    print("  - calculate_kelvin_phase: 计算Kelvin波相位")
    print("  - phase_composite: 相位合成分析")
    print("  - lag_composite: 滞后合成分析")
    print("\nExample usage:")
    print("  >>> from wave_tools.phase import meridional_projection, calculate_kelvin_phase")
    print("  >>> kelvin_eq = meridional_projection(kelvin_data, lat)")
    print("  >>> phase = calculate_kelvin_phase(kelvin_eq, V_peak)")






























const socket = io();

const personnelList = document.getElementById('personnel-list');
const alertList = document.getElementById('alert-list');
const fpsBadge = document.getElementById('fps-badge');
const targetCount = document.getElementById('target-count');
const metricFps = document.getElementById('metric-fps');
const metricTargets = document.getElementById('metric-targets');
const metricAlerts = document.getElementById('metric-alerts');

let alertCounter = 0;

socket.on('connect', () => {
    addAlert('info', '已连接至监控服务，系统就绪');
});

socket.on('disconnect', () => {
    addAlert('warning', '与监控服务器断开连接，正在等待重连');
});

socket.on('targets_update', (data) => {
    updatePersonnelList(data.targets || []);
    updateMetrics(data);
});

socket.on('alert', (data) => {
    alertCounter++;
    metricAlerts.textContent = alertCounter;
    const level = data.type === 'patient_violation' || data.type === 'unauthorized_close' ? 'critical' : 'warning';
    addAlert(level, data.message, data.screenshot_url);
});

function formatDoseRate(uSvH) {
    if (!Number.isFinite(uSvH)) return '--';
    if (uSvH >= 1000) return (uSvH / 1000).toFixed(2) + ' mSv/h';
    return uSvH.toFixed(1) + ' uSv/h';
}

function formatDose(uSv) {
    if (!Number.isFinite(uSv)) return '--';
    if (uSv >= 1000) return (uSv / 1000).toFixed(3) + ' mSv';
    return uSv.toFixed(2) + ' uSv';
}

function formatVec3(values) {
    if (!Array.isArray(values) || values.length < 3) return '--';
    return values.slice(0, 3).map(v => Number(v || 0).toFixed(2)).join(', ');
}

function updatePersonnelList(targets) {
    if (targets.length === 0) {
        personnelList.innerHTML = '<div class="empty-state">当前监控区域无人</div>';
        targetCount.textContent = '0 人';
        metricTargets.textContent = '0';
        return;
    }
    targetCount.textContent = targets.length + ' 人';
    metricTargets.textContent = targets.length;

    personnelList.innerHTML = targets.map(t => {
        const levelClass = t.alert_level || 'normal';
        const doseRate = Number(t.dose_rate_uSv_h || 0);
        const doseClass = doseRate >= 100 ? 'dose-danger' : (doseRate >= 10 ? 'dose-warning' : 'dose-safe');
        const confidence = Number(t.identity_confidence || 0);
        const detectorConfidence = Number(t.detector_confidence || 0);
        const fusionConfidence = Number(t.fusion_confidence || 0);
        const lidarPoints = Number(t.lidar_point_count || 0);
        const hasLidar = fusionConfidence > 0 && lidarPoints > 0;
        const status = t.identity_status || 'unknown';

        return `<div class="person-item ${levelClass}">
            <div class="person-main">
                <span class="person-id">#${t.track_id}</span>
                <span class="person-name">${t.name}</span>
                <span class="person-role-tag">${t.role}</span>
            </div>
            <div class="person-data">
                <span class="person-dist ${hasLidar ? 'lidar-live' : 'lidar-wait'}">${hasLidar ? Number(t.distance_m || 0).toFixed(2) + ' m 雷达' : '等待雷达'}</span>
                <span class="person-dose ${doseClass}">${formatDoseRate(doseRate)}</span>
                <span class="identity-chip ${status}">ID ${confidence.toFixed(2)} · DET ${detectorConfidence.toFixed(2)} · LIDAR ${fusionConfidence.toFixed(2)} / ${lidarPoints}点 · ${status}</span>
            </div>
            <div class="person-data">
                <span class="person-dose">累计 ${formatDose(Number(t.cumulative_dose_uSv || 0))}</span>
                <span class="person-dose">证据帧 ${t.evidence_count || 0}</span>
                <span class="person-dose">${t.radionuclide || '--'} · ${t.dose_method || 'fallback'} · ${t.dose_confidence || 'low'}</span>
                <span class="person-dose">来源 ${t.source_name || '--'}</span>
            </div>
            <div class="person-data lidar-coords">
                <span class="person-dose">W(${formatVec3(t.position_world_m)})</span>
                <span class="person-dose">L(${formatVec3(t.position_lidar_m)})</span>
            </div>
        </div>`;
    }).join('');
}

function updateMetrics(data) {
    if (data.fps !== undefined) {
        const fps = data.fps.toFixed(1);
        metricFps.textContent = fps;
        fpsBadge.textContent = fps + ' FPS';
    }
}

function addAlert(level, message, evidenceUrl = '') {
    const now = new Date();
    const time = `${String(now.getHours()).padStart(2,'0')}:${String(now.getMinutes()).padStart(2,'0')}:${String(now.getSeconds()).padStart(2,'0')}`;
    const item = document.createElement('div');
    item.className = `alert-item ${level}`;
    const evidence = evidenceUrl ? `<a class="evidence-link" href="${evidenceUrl}" target="_blank">证据</a>` : '';
    item.innerHTML = `<span class="alert-time">${time}</span><span class="alert-msg">${message}</span>${evidence}`;
    alertList.prepend(item);
    while (alertList.children.length > 50) {
        alertList.removeChild(alertList.lastChild);
    }
}

async function refreshRuntimeStatus() {
    try {
        const resp = await fetch('/api/status');
        const data = await resp.json();
        const lidarMetric = document.getElementById('metric-lidar');
        if (lidarMetric) lidarMetric.textContent = data.face_gpu ? 'GPU' : 'CPU';
    } catch (err) {
        console.error(err);
    }
}

refreshRuntimeStatus();
setInterval(refreshRuntimeStatus, 5000);

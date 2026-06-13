from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import exp, log


@dataclass(frozen=True)
class Radionuclide:
    """External dose-rate metadata for common nuclear-medicine radionuclides.

    dose_rate_constant_uSv_m2_per_MBq_h is an approximate air-kerma/effective
    dose-rate constant at 1 m per MBq for an unshielded point source. Patient
    attenuation, uptake, excretion, shielding, and instrument calibration must
    be applied for clinical release decisions.
    """

    symbol: str
    name: str
    half_life_h: float
    dose_rate_constant_uSv_m2_per_MBq_h: float
    primary_photons: str
    clinical_use: str
    source_note: str
    chinese_name: str = ""
    emission_type: str = ""
    typical_activity: str = ""
    nominal_activity_mbq: float = 0.0
    protection_note: str = ""
    radiopharmaceuticals: tuple[str, ...] = ()
    oncology_use: str = ""
    route: str = ""
    patient_kinetics: str = ""
    monitoring_relevance: str = ""
    patient_instruction: str = ""
    data_confidence: str = "guideline / label range"
    references: tuple[str, ...] = ()


RADIONUCLIDES: dict[str, Radionuclide] = {
    "I-131": Radionuclide(
        symbol="I-131",
        name="Iodine-131",
        chinese_name="碘-131",
        half_life_h=8.02 * 24,
        dose_rate_constant_uSv_m2_per_MBq_h=0.0523,
        primary_photons="364 keV gamma; beta minus therapy component",
        emission_type="β- 治疗核素 + γ 外照射",
        clinical_use="Thyroid cancer / hyperthyroidism therapy",
        oncology_use="分化型甲状腺癌术后清甲、残留或转移灶治疗；也可用于甲亢治疗。",
        radiopharmaceuticals=("NaI-131 胶囊/溶液",),
        route="口服为主",
        typical_activity="甲状腺癌治疗常见约 1.1-7.4 GBq；甲亢通常更低，按医嘱个体化。",
        nominal_activity_mbq=3700.0,
        patient_kinetics="摄取于甲状腺组织，未摄取部分主要经尿液排出；真实外照射强度受摄取率、排泄、屏蔽和时间影响很大。",
        protection_note="重点关注住院隔离、1 m 实测剂量率、排泄污染和出院后家庭接触限制。",
        patient_instruction="减少近距离长时间接触，多饮水、勤排尿，按医院要求单独如厕/清洁并遵守出院限制。",
        monitoring_relevance="最适合作为本系统重点示例：患者可能需要隔离，且出院后仍有随时间衰减的外照射与接触管理问题。",
        source_note="MIRD/ICRP-107 air kerma constant converted to uSv m2/(MBq h).",
        references=("SNMMI thyroid cancer patient information", "GBZ 120-2020", "ICRP-107 physical decay data"),
    ),
    "Tc-99m": Radionuclide(
        symbol="Tc-99m",
        name="Technetium-99m",
        chinese_name="锝-99m",
        half_life_h=6.015,
        dose_rate_constant_uSv_m2_per_MBq_h=0.0184,
        primary_photons="140 keV gamma",
        emission_type="γ 显像核素",
        clinical_use="SPECT diagnostic imaging",
        oncology_use="骨转移筛查、甲状旁腺/心肌/肾功能等 SPECT 诊断，肿瘤医院常用于骨显像和功能评估。",
        radiopharmaceuticals=("99mTc-MDP/HDP 骨显像", "99mTc-MIBI", "99mTc-DTPA/MAG3/DMSA", "99mTc-硫胶体"),
        route="静脉注射为主",
        typical_activity="骨显像成人常见约 300-740 MBq，平均约 500 MBq；其他检查按药物和流程不同。",
        nominal_activity_mbq=500.0,
        patient_kinetics="不同药物分布差异大；骨显像药物主要反映骨代谢，部分经泌尿系统排泄。",
        protection_note="半衰期短，主要用于诊断流程中的短时接触管理；注意注射后候诊区和检查路径。",
        patient_instruction="按检查要求饮水、排尿，减少不必要逗留；遵从核医学科候诊与检查流程。",
        monitoring_relevance="适合记录注射后短时接触史，剂量风险通常低于治疗核素，但候诊区人流量大，适合做流程追溯。",
        source_note="MIRD/ICRP-107 air kerma constant converted to uSv m2/(MBq h).",
        references=("EANM bone scintigraphy guideline", "ICRP-107 physical decay data"),
    ),
    "F-18": Radionuclide(
        symbol="F-18",
        name="Fluorine-18",
        chinese_name="氟-18",
        half_life_h=109.8 / 60,
        dose_rate_constant_uSv_m2_per_MBq_h=0.1348,
        primary_photons="511 keV annihilation photons",
        emission_type="β+ 正电子；湮灭产生 511 keV 光子",
        clinical_use="PET diagnostic imaging, e.g. FDG PET/CT",
        oncology_use="肿瘤 PET/CT 主力核素，常用于代谢显像、分期、疗效评估、复发监测；不同示踪剂对应不同靶点。",
        radiopharmaceuticals=("18F-FDG", "18F-PSMA", "18F-FAPI", "18F-NaF", "18F-FLT"),
        route="静脉注射",
        typical_activity="18F-FDG PET 成人常见约 175-350 MBq 或 2.5-5.0 MBq/kg；具体按设备和流程。",
        nominal_activity_mbq=300.0,
        patient_kinetics="半衰期约 110 分钟，FDG 主要反映葡萄糖代谢；注射后需要安静候诊，部分经尿液排泄。",
        protection_note="511 keV 光子穿透力强，注射后候诊、检查路径和陪护接触要关注距离与时间。",
        patient_instruction="FDG 检查前按医嘱禁食控糖，注射后安静休息，检查后适当饮水排尿。",
        monitoring_relevance="适合展示高能光子、短半衰期和候诊路径管理，系统应重点记录注射后 0-3 小时接触。",
        source_note="MIRD/ICRP-107 air kerma coefficient converted to uSv m2/(MBq h).",
        references=("EANM/SNMMI 18F-FDG procedure guidance", "ICRP-107 physical decay data"),
    ),
    "Lu-177": Radionuclide(
        symbol="Lu-177",
        name="Lutetium-177",
        chinese_name="镥-177",
        half_life_h=6.65 * 24,
        dose_rate_constant_uSv_m2_per_MBq_h=0.00475,
        primary_photons="113 keV and 208 keV gamma; beta minus therapy component",
        emission_type="β- 治疗核素 + 低能 γ",
        clinical_use="Radioligand therapy, e.g. Lu-177 DOTATATE / PSMA",
        oncology_use="神经内分泌肿瘤 PRRT、PSMA 阳性转移性前列腺癌等靶向放射性配体治疗。",
        radiopharmaceuticals=("177Lu-DOTATATE / Lutathera", "177Lu-PSMA-617 / Pluvicto", "其他 Lu-177 靶向配体"),
        route="静脉输注/注射",
        typical_activity="Lu-177 DOTATATE 常见 7.4 GBq 每 8 周共 4 次；Lu-177 PSMA 常见 7.4 GBq 每 6 周最多 6 次。",
        nominal_activity_mbq=7400.0,
        patient_kinetics="靶向配体进入肿瘤或受体表达组织，未结合部分经尿液等途径排泄；治疗后早期排泄污染管理重要。",
        protection_note="外照射常数较低但治疗活度高，应结合患者体表或 1 m 实测剂量率、排泄污染和治疗区路径管理。",
        patient_instruction="治疗后按医嘱饮水排尿，注意厕所污染控制，短期避免与孕妇儿童近距离长时间接触。",
        monitoring_relevance="适合展示高活度靶向治疗、低能 γ 可追踪和接触史数据库的真实医院应用价值。",
        source_note="MIRD/ICRP-107 air kerma constant converted to uSv m2/(MBq h).",
        references=("DailyMed Pluvicto label", "SNMMI Lu-177 DOTATATE technologist guidance", "ICRP-107 physical decay data"),
    ),
    "Ga-68": Radionuclide(
        symbol="Ga-68",
        name="Gallium-68",
        chinese_name="镓-68",
        half_life_h=67.71 / 60,
        dose_rate_constant_uSv_m2_per_MBq_h=0.1289,
        primary_photons="511 keV annihilation photons",
        emission_type="β+ 正电子；湮灭产生 511 keV 光子",
        clinical_use="PET diagnostic imaging, e.g. DOTATATE / PSMA",
        oncology_use="前列腺癌 PSMA PET、神经内分泌肿瘤生长抑素受体 PET，以及部分新型靶向 PET 显像。",
        radiopharmaceuticals=("68Ga-PSMA-11", "68Ga-DOTATATE/DOTATOC", "68Ga-FAPI"),
        route="静脉注射",
        typical_activity="68Ga-PSMA 常见约 1.8-2.2 MBq/kg；68Ga-DOTATATE 通常约 100-200 MBq，按流程调整。",
        nominal_activity_mbq=150.0,
        patient_kinetics="半衰期约 68 分钟，短时间内快速衰减；不同配体有不同靶向分布和排泄路径。",
        protection_note="半衰期短，适合按时间窗管理注射后短时接触；511 keV 光子仍需关注距离。",
        patient_instruction="按检查流程候诊和排尿，注射后短时间内减少不必要陪护接触。",
        monitoring_relevance="适合展示短半衰期 PET 注射后路径管理，系统可按注射时间快速下调风险等级。",
        source_note="MIRD/ICRP-107 air kerma coefficient converted to uSv m2/(MBq h).",
        references=("EANM/SNMMI PSMA PET guideline", "ICRP-107 physical decay data"),
    ),
}


def get_radionuclide(symbol: str) -> Radionuclide:
    return RADIONUCLIDES.get(symbol, RADIONUCLIDES["I-131"])


def remaining_activity(activity_mbq: float, elapsed_h: float, half_life_h: float) -> float:
    if activity_mbq <= 0:
        return 0.0
    if elapsed_h <= 0:
        return activity_mbq
    return activity_mbq * exp(-log(2) * elapsed_h / half_life_h)


def dose_rate_uSv_h(
    distance_m: float,
    activity_mbq: float,
    radionuclide: str = "I-131",
    elapsed_h: float = 0.0,
    attenuation_factor: float = 1.0,
) -> float:
    """Estimate external dose rate using inverse-square point-source geometry."""

    if distance_m < 0.1:
        distance_m = 0.1
    nuclide = get_radionuclide(radionuclide)
    activity_now = remaining_activity(activity_mbq, elapsed_h, nuclide.half_life_h)
    return (
        nuclide.dose_rate_constant_uSv_m2_per_MBq_h
        * activity_now
        * attenuation_factor
        / (distance_m * distance_m)
    )


def contact_dose_uSv(
    distance_m: float,
    duration_s: float,
    activity_mbq: float,
    radionuclide: str = "I-131",
    elapsed_h: float = 0.0,
    attenuation_factor: float = 1.0,
) -> float:
    hours = max(0.0, duration_s) / 3600.0
    return dose_rate_uSv_h(
        distance_m=distance_m,
        activity_mbq=activity_mbq,
        radionuclide=radionuclide,
        elapsed_h=elapsed_h,
        attenuation_factor=attenuation_factor,
    ) * hours


def radiation_catalog() -> list[dict]:
    return [
        {
            "symbol": n.symbol,
            "name": n.name,
            "half_life_h": n.half_life_h,
            "dose_rate_constant_uSv_m2_per_MBq_h": n.dose_rate_constant_uSv_m2_per_MBq_h,
            "primary_photons": n.primary_photons,
            "clinical_use": n.clinical_use,
            "source_note": n.source_note,
            "chinese_name": n.chinese_name,
            "emission_type": n.emission_type,
            "typical_activity": n.typical_activity,
            "nominal_activity_mbq": n.nominal_activity_mbq,
            "protection_note": n.protection_note,
            "radiopharmaceuticals": list(n.radiopharmaceuticals),
            "oncology_use": n.oncology_use,
            "route": n.route,
            "patient_kinetics": n.patient_kinetics,
            "monitoring_relevance": n.monitoring_relevance,
            "patient_instruction": n.patient_instruction,
            "data_confidence": n.data_confidence,
            "references": list(n.references),
        }
        for n in RADIONUCLIDES.values()
    ]


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def hours_since(value: str | None, now: datetime | None = None) -> float:
    start = parse_time(value)
    if start is None:
        return 0.0
    now = now or datetime.now()
    return max(0.0, (now - start).total_seconds() / 3600.0)


def profile_dose_rate_uSv_h(
    profile: dict | None,
    distance_m: float,
    fallback_radionuclide: str = "I-131",
    fallback_activity_mbq: float = 5550,
    fallback_attenuation_factor: float = 1.0,
    now: datetime | None = None,
) -> tuple[float, dict]:
    """Estimate dose rate using a patient-specific radiation profile.

    Priority:
    1. Discharge/release measured dose rate at 1 m with effective half-life.
    2. Profile initial/residual activity with effective or physical half-life.
    3. Global fallback defaults.
    """

    profile = profile or {}
    radionuclide = profile.get("radionuclide") or fallback_radionuclide
    nuclide = get_radionuclide(radionuclide)
    attenuation = float(profile.get("attenuation_factor") or fallback_attenuation_factor or 1.0)
    effective_half_life_h = float(profile.get("effective_half_life_h") or nuclide.half_life_h)

    release_rate = profile.get("release_dose_rate_1m_uSv_h")
    release_time = profile.get("release_time")
    if release_rate not in (None, ""):
        elapsed_h = hours_since(release_time, now)
        rate_1m = float(release_rate) * exp(-log(2) * elapsed_h / effective_half_life_h)
        if distance_m < 0.1:
            distance_m = 0.1
        return rate_1m * attenuation / (distance_m * distance_m), {
            "radionuclide": radionuclide,
            "activity_mbq": float(profile.get("administered_activity_mbq") or fallback_activity_mbq),
            "method": "release_dose_rate",
            "elapsed_h": elapsed_h,
            "effective_half_life_h": effective_half_life_h,
            "confidence": profile.get("confidence_level") or "high",
        }

    administered_activity = float(profile.get("administered_activity_mbq") or fallback_activity_mbq)
    start_time = profile.get("administration_time") or profile.get("created_at")
    elapsed_h = hours_since(start_time, now)
    activity_now = remaining_activity(administered_activity, elapsed_h, effective_half_life_h)
    return dose_rate_uSv_h(
        distance_m=distance_m,
        activity_mbq=activity_now,
        radionuclide=radionuclide,
        attenuation_factor=attenuation,
    ), {
        "radionuclide": radionuclide,
        "activity_mbq": activity_now,
        "method": "profile_activity" if profile else "global_fallback",
        "elapsed_h": elapsed_h,
        "effective_half_life_h": effective_half_life_h,
        "confidence": profile.get("confidence_level") or ("medium" if profile else "low"),
    }

from datetime import datetime


class DocAgent:
    """Sub-agent — generates a Markdown summary of the full pipeline run."""

    def generate(
        self,
        model_types: list[str],
        model_params: dict,
        test_results: dict,
        mc_params: dict,
    ) -> str:
        lines = []
        lines.append("# 统计预测平台 — 运行报告")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        lines.append("## 模型概览")
        lines.append(f"训练模型数量: {len(model_types)}")
        for mt in model_types:
            params = model_params.get(mt, {})
            lines.append(f"- **{mt}**: 参数 = {params if params else '默认'}")
        lines.append("")

        lines.append("## 测试指标")
        lines.append("| 模型 | MSE | MAE | RMSE | R² |")
        lines.append("|------|-----|-----|------|----|")
        for mt, metrics in test_results.items():
            lines.append(
                f"| {mt} | {metrics.get('MSE', '-')} | {metrics.get('MAE', '-')} "
                f"| {metrics.get('RMSE', '-')} | {metrics.get('R2', '-')} |"
            )
        lines.append("")

        lines.append("## 蒙特卡洛模拟参数")
        lines.append(f"- 模拟次数: {mc_params.get('n_simulations', 1000)}")
        lines.append(f"- 置信水平: {mc_params.get('confidence', 0.95)}")
        lines.append("")

        lines.append("## 建议")
        r2_scores = []
        for mt, m in test_results.items():
            if m.get("R2") is not None:
                r2_scores.append((mt, m["R2"]))
        if r2_scores:
            best = max(r2_scores, key=lambda x: x[1])
            lines.append(f"推荐模型: **{best[0]}** (R² = {best[1]:.4f})")
        else:
            lines.append("无法确定最佳模型（R² 不可用）。")

        return "\n".join(lines)

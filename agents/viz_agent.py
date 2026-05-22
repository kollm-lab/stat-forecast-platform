class VizAgent:
    """Sub-agent — converts raw model/simulation output into ECharts-ready JSON."""

    def format_for_echarts(
        self,
        model_name: str,
        predictions: list[float],
        actuals: list[float],
        lower_bound: list[float] = None,
        upper_bound: list[float] = None,
        metrics: dict = None,
        distribution: dict = None,
    ) -> dict:
        n = len(predictions)
        x_axis = list(range(1, n + 1))

        prediction_curve = {
            "title": f"{model_name} — 预测曲线",
            "xAxis": x_axis,
            "series": [
                {"name": "实际值", "data": actuals, "type": "line", "smooth": True},
                {"name": "预测值", "data": predictions, "type": "line", "smooth": True},
            ],
        }

        if lower_bound and upper_bound:
            prediction_curve["series"].append(
                {
                    "name": "置信下界",
                    "data": lower_bound,
                    "type": "line",
                    "lineStyle": {"type": "dashed", "color": "#91cc75"},
                    "itemStyle": {"color": "#91cc75"},
                }
            )
            prediction_curve["series"].append(
                {
                    "name": "置信上界",
                    "data": upper_bound,
                    "type": "line",
                    "lineStyle": {"type": "dashed", "color": "#ee6666"},
                    "itemStyle": {"color": "#ee6666"},
                }
            )

        error_chart = self._build_error_chart(model_name, predictions, actuals, metrics)

        heatmap_data = None
        if distribution:
            heatmap_data = self._build_distribution_heatmap(model_name, distribution)

        return {
            "model_name": model_name,
            "prediction_curve": prediction_curve,
            "error_chart": error_chart,
            "heatmap": heatmap_data,
            "metrics": metrics,
        }

    def _build_error_chart(
        self, model_name: str, predictions: list[float], actuals: list[float], metrics: dict = None
    ) -> dict:
        errors = [abs(p - a) for p, a in zip(predictions, actuals)]
        x_axis = list(range(1, len(errors) + 1))

        chart = {
            "title": f"{model_name} — 误差分析",
            "xAxis": x_axis,
            "series": [
                {
                    "name": "绝对误差",
                    "data": errors,
                    "type": "bar",
                }
            ],
        }

        if metrics:
            chart["metrics"] = metrics

        return chart

    def _build_distribution_heatmap(self, model_name: str, distribution: dict) -> dict:
        hist = distribution.get("histogram", [])
        bin_edges = distribution.get("bin_edges", [])

        bins = []
        for i in range(min(len(hist), len(bin_edges) - 1)):
            bins.append({
                "range": f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}",
                "count": hist[i],
            })

        return {
            "title": f"{model_name} — 分布热力图数据",
            "bins": bins,
            "mean": distribution.get("mean"),
            "std": distribution.get("std"),
            "median": distribution.get("median"),
            "p5": distribution.get("p5"),
            "p95": distribution.get("p95"),
        }

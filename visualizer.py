"""
经济模型可视化模块
Economic Model Visualization Module

基于KISS原则的简洁可视化，聚焦核心经济指标：
1. GDP(家庭收入)变化
2. 各行业产出动态  
3. 价格水平变化
4. 效用和成本对比

避免复杂动画和过度工程化，提供清晰直观的经济分析图表。
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Optional, Tuple
import os

from model import ProductionNetwork


class EconomyVisualizer:
    """
    经济模型可视化类
    
    提供简洁清晰的经济指标图表，便于：
    1. 理解经济动态演化过程
    2. 分析政策冲击的影响效果
    3. 进行跨国经济对比
    4. 导出数据用于进一步分析
    """
    
    def __init__(self, model: ProductionNetwork):
        """
        初始化可视化器
        
        Args:
            model: 生产网络经济模型实例
        """
        self.model = model
        self.setup_matplotlib()
    
    def setup_matplotlib(self):
        """配置matplotlib，确保在不同环境下的兼容性"""
        # 设置字体和样式
        plt.style.use('default')
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        
        # 设置中文字体支持（如果需要）
        try:
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass  # 使用默认字体
    
    def plot_key_indicators(self, shock_period: Optional[int] = None, 
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        绘制核心经济指标图表
        
        创建2x2子图布局，展示：
        1. GDP(家庭收入)时间序列
        2. 各行业产出时间序列  
        3. 平均价格水平时间序列
        4. 效用与成本对比
        
        Args:
            shock_period: 冲击发生的时期，用于添加标记线
            save_path: 图像保存路径，若为None则不保存
            
        Returns:
            plt.Figure: matplotlib图形对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Economic Model - Key Indicators', fontsize=16, fontweight='bold')
        
        # 获取历史数据
        history_0 = self.model.get_history(0)
        history_1 = self.model.get_history(1)
        
        if not history_0['income']:  # 检查是否有数据
            print("Warning: No simulation data available for visualization")
            return fig
        
        periods = range(len(history_0['income']))
        
        # 1. GDP(家庭收入)变化
        axes[0, 0].plot(periods, history_0['income'], 'b-', label='Country 1', linewidth=2)
        axes[0, 0].plot(periods, history_1['income'], 'r-', label='Country 2', linewidth=2)
        axes[0, 0].set_title('GDP (Household Income)')
        axes[0, 0].set_xlabel('Period')
        axes[0, 0].set_ylabel('Income Level')
        axes[0, 0].legend()
        
        # 2. 各行业产出（选择前3个行业）
        ax = axes[0, 1]
        colors = ['b-', 'g-', 'm-', 'c-']
        
        for i in range(min(3, len(history_0['Y'][0]) if history_0['Y'] else 0)):
            y_series_0 = [y[i] for y in history_0['Y']]
            y_series_1 = [y[i] for y in history_1['Y']]
            
            ax.plot(periods, y_series_0, colors[i], label=f'Country 1 - Industry {i+1}', linewidth=1.5)
            ax.plot(periods, y_series_1, colors[i], linestyle='--', label=f'Country 2 - Industry {i+1}', linewidth=1.5)
        
        ax.set_title('Industry Output (Top 3 Industries)')
        ax.set_xlabel('Period')
        ax.set_ylabel('Output Level')
        ax.legend(fontsize=8)
        
        # 3. 平均价格水平
        if history_0['prices']:
            avg_prices_0 = [np.mean(p) for p in history_0['prices']]
            avg_prices_1 = [np.mean(p) for p in history_1['prices']]
            
            axes[1, 0].plot(periods, avg_prices_0, 'b-', label='Country 1', linewidth=2)
            axes[1, 0].plot(periods, avg_prices_1, 'r-', label='Country 2', linewidth=2)
        
        axes[1, 0].set_title('Average Price Level')
        axes[1, 0].set_xlabel('Period')
        axes[1, 0].set_ylabel('Price Index')
        axes[1, 0].legend()
        
        # 4. 效用与成本对比
        axes[1, 1].plot(periods, history_0['utility'], 'b-', label='Country 1 Utility', linewidth=2)
        axes[1, 1].plot(periods, history_1['utility'], 'r-', label='Country 2 Utility', linewidth=2)
        
        # 使用右轴显示成本
        ax2 = axes[1, 1].twinx()
        ax2.plot(periods, history_0['cost'], 'b:', label='Country 1 Cost', linewidth=2)
        ax2.plot(periods, history_1['cost'], 'r:', label='Country 2 Cost', linewidth=2)
        ax2.set_ylabel('Total Cost', color='gray')
        
        axes[1, 1].set_title('Utility vs Cost')
        axes[1, 1].set_xlabel('Period')
        axes[1, 1].set_ylabel('Utility Level')
        axes[1, 1].legend(loc='upper left')
        ax2.legend(loc='upper right')
        
        # 添加冲击时点标记线
        if shock_period is not None:
            for ax in axes.flat:
                ax.axvline(x=shock_period, color='red', linestyle=':', alpha=0.7, linewidth=2, label='Shock')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Key indicators chart saved to: {save_path}")
        
        return fig
    
    def plot_shock_impact(self, shock_period: int, save_path: Optional[str] = None) -> plt.Figure:
        """
        绘制冲击影响对比图
        
        展示冲击前后的经济指标变化，便于政策效果分析。
        
        Args:
            shock_period: 冲击发生的时期
            save_path: 图像保存路径
            
        Returns:
            plt.Figure: matplotlib图形对象
        """
        if self.model.pre_shock_state is None:
            print("Warning: No pre-shock state data available")
            return plt.figure()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Economic Shock Impact Analysis', fontsize=16, fontweight='bold')
        
        # 计算冲击前后的变化率
        impact_data = self._calculate_shock_impact()
        
        countries = ['Country 1', 'Country 2']
        x_pos = np.arange(len(countries))
        width = 0.35
        
        # 1. GDP变化率
        gdp_changes = [impact_data[c]['gdp_change'] for c in range(2)]
        bars1 = axes[0, 0].bar(x_pos, gdp_changes, width, 
                              color=['blue', 'red'], alpha=0.7)
        axes[0, 0].set_title('GDP Change Rate (%)')
        axes[0, 0].set_ylabel('Change Rate (%)')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(countries)
        axes[0, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars1, gdp_changes):
            height = bar.get_height()
            axes[0, 0].annotate(f'{value:.2f}%',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3 if height >= 0 else -15),
                               textcoords="offset points",
                               ha='center', va='bottom' if height >= 0 else 'top')
        
        # 2. 效用变化率
        utility_changes = [impact_data[c]['utility_change'] for c in range(2)]
        bars2 = axes[0, 1].bar(x_pos, utility_changes, width,
                              color=['blue', 'red'], alpha=0.7)
        axes[0, 1].set_title('Utility Change Rate (%)')
        axes[0, 1].set_ylabel('Change Rate (%)')
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(countries)
        axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 3. 各行业产出变化（热力图形式）
        industry_changes = np.array([impact_data[c]['industry_changes'] for c in range(2)])
        im = axes[1, 0].imshow(industry_changes, cmap='RdBu_r', aspect='auto', 
                              vmin=-10, vmax=10)
        axes[1, 0].set_title('Industry Output Changes (%)')
        axes[1, 0].set_xlabel('Industry')
        axes[1, 0].set_ylabel('Country')
        axes[1, 0].set_yticks(range(2))
        axes[1, 0].set_yticklabels(countries)
        
        # 添加数值标注
        for i in range(2):
            for j in range(len(industry_changes[i])):
                text = axes[1, 0].text(j, i, f'{industry_changes[i, j]:.1f}%',
                                     ha="center", va="center", color="black", fontweight='bold')
        
        # 添加颜色条
        plt.colorbar(im, ax=axes[1, 0], label='Change Rate (%)')
        
        # 4. 贸易影响
        export_changes = [impact_data[c]['export_change'] for c in range(2)]
        bars4 = axes[1, 1].bar(x_pos, export_changes, width,
                              color=['blue', 'red'], alpha=0.7)
        axes[1, 1].set_title('Export Change Rate (%)')
        axes[1, 1].set_ylabel('Change Rate (%)')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(countries)
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Shock impact chart saved to: {save_path}")
        
        return fig
    
    def _calculate_shock_impact(self) -> Dict:
        """计算冲击前后的经济指标变化"""
        impact_data = {}
        
        for country in range(2):
            pre_state = self.model.pre_shock_state[country]
            current_state = self.model.get_current_state(country)
            
            # GDP变化率
            gdp_change = ((current_state.I - pre_state.I) / pre_state.I) * 100 if pre_state.I > 0 else 0
            
            # 效用变化率
            pre_utility = self.model.utility_function(country, pre_state)
            current_utility = self.model.utility_function(country, current_state)
            utility_change = ((current_utility - pre_utility) / pre_utility) * 100 if pre_utility > 0 else 0
            
            # 各行业产出变化率
            industry_changes = []
            for i in range(len(current_state.Y)):
                if pre_state.Y[i] > 0:
                    change = ((current_state.Y[i] - pre_state.Y[i]) / pre_state.Y[i]) * 100
                    industry_changes.append(change)
                else:
                    industry_changes.append(0)
            
            # 出口变化率
            pre_export = np.sum(pre_state.Export)
            current_export = np.sum(current_state.Export)
            export_change = ((current_export - pre_export) / pre_export) * 100 if pre_export > 0 else 0
            
            impact_data[country] = {
                'gdp_change': gdp_change,
                'utility_change': utility_change,
                'industry_changes': industry_changes,
                'export_change': export_change
            }
        
        return impact_data
    
    def save_data_to_csv(self, output_dir: str = "output"):
        """
        将模拟数据导出为CSV文件
        
        导出内容包括：
        1. 各国GDP时间序列
        2. 各国各行业产出时间序列
        3. 价格和效用数据
        4. 冲击影响分析结果
        
        Args:
            output_dir: 输出目录路径
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        for country in range(2):
            history = self.model.get_history(country)
            
            if not history['income']:
                print(f"Warning: No data available for Country {country + 1}")
                continue
            
            # 1. 主要经济指标
            main_data = pd.DataFrame({
                'Period': range(len(history['income'])),
                'GDP': history['income'],
                'Utility': history['utility'],
                'Total_Cost': history['cost'],
                'Export_Total': history['export'],
                'Avg_Consumption': history['consumption'],
                'Avg_Intermediate': history['intermediate']
            })
            
            main_file = os.path.join(output_dir, f'country_{country + 1}_main_indicators.csv')
            main_data.to_csv(main_file, index=False)
            print(f"Main indicators saved: {main_file}")
            
            # 2. 行业产出详细数据
            if history['Y']:
                industry_data = pd.DataFrame()
                industry_data['Period'] = range(len(history['Y']))
                
                for i in range(len(history['Y'][0])):
                    industry_data[f'Industry_{i + 1}_Output'] = [y[i] for y in history['Y']]
                
                industry_file = os.path.join(output_dir, f'country_{country + 1}_industry_output.csv')
                industry_data.to_csv(industry_file, index=False)
                print(f"Industry output saved: {industry_file}")
            
            # 3. 价格数据
            if history['prices']:
                price_data = pd.DataFrame()
                price_data['Period'] = range(len(history['prices']))
                
                for i in range(len(history['prices'][0])):
                    price_data[f'Industry_{i + 1}_Price'] = [p[i] for p in history['prices']]
                
                price_data['Average_Price'] = [np.mean(p) for p in history['prices']]
                
                price_file = os.path.join(output_dir, f'country_{country + 1}_prices.csv')
                price_data.to_csv(price_file, index=False)
                print(f"Price data saved: {price_file}")
        
        # 4. 冲击影响分析（如果有冲击前数据）
        if self.model.pre_shock_state:
            impact_data = self._calculate_shock_impact()
            
            impact_df = pd.DataFrame({
                'Country': ['Country 1', 'Country 2'],
                'GDP_Change_Percent': [impact_data[0]['gdp_change'], impact_data[1]['gdp_change']],
                'Utility_Change_Percent': [impact_data[0]['utility_change'], impact_data[1]['utility_change']],
                'Export_Change_Percent': [impact_data[0]['export_change'], impact_data[1]['export_change']]
            })
            
            impact_file = os.path.join(output_dir, 'shock_impact_summary.csv')
            impact_df.to_csv(impact_file, index=False)
            print(f"Shock impact summary saved: {impact_file}")
    
    def create_summary_report(self, output_dir: str = "output") -> str:
        """
        生成文本形式的模拟结果摘要报告
        
        Args:
            output_dir: 输出目录
            
        Returns:
            str: 报告文件路径
        """
        os.makedirs(output_dir, exist_ok=True)
        report_file = os.path.join(output_dir, 'simulation_report.txt')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=== Economic Simulation Report ===\n\n")
            
            # 基本信息
            f.write("Simulation Parameters:\n")
            f.write(f"- Countries: {self.model.countries}\n")
            f.write(f"- Industries per country: {self.model.params.N}\n")
            f.write(f"- Simulation periods: {len(self.model.get_history(0)['income'])}\n\n")
            
            # 最终状态
            f.write("Final Economic State:\n")
            for country in range(self.model.countries):
                state = self.model.get_current_state(country)
                history = self.model.get_history(country)
                
                f.write(f"\nCountry {country + 1}:\n")
                f.write(f"  GDP (Household Income): {state.I:.4f}\n")
                f.write(f"  Utility Level: {self.model.utility_function(country, state):.4f}\n")
                f.write(f"  Total Export: {np.sum(state.Export):.4f}\n")
                
                f.write("  Industry Output:\n")
                for i, output in enumerate(state.Y):
                    f.write(f"    Industry {i + 1}: {output:.4f}\n")
            
            # 冲击影响分析（如果有）
            if self.model.pre_shock_state:
                f.write("\n=== Shock Impact Analysis ===\n")
                impact_data = self._calculate_shock_impact()
                
                for country in range(self.model.countries):
                    f.write(f"\nCountry {country + 1} Changes:\n")
                    f.write(f"  GDP Change: {impact_data[country]['gdp_change']:+.2f}%\n")
                    f.write(f"  Utility Change: {impact_data[country]['utility_change']:+.2f}%\n")
                    f.write(f"  Export Change: {impact_data[country]['export_change']:+.2f}%\n")
                    
                    f.write("  Industry Output Changes:\n")
                    for i, change in enumerate(impact_data[country]['industry_changes']):
                        f.write(f"    Industry {i + 1}: {change:+.2f}%\n")
            
            f.write(f"\nReport generated successfully.\n")
        
        print(f"Summary report saved: {report_file}")
        return report_file


# 便利函数：快速可视化
def quick_visualize(model: ProductionNetwork, shock_period: Optional[int] = None, 
                   output_dir: str = "output"):
    """
    快速生成完整的可视化和数据导出
    
    Args:
        model: 经济模型实例
        shock_period: 冲击时期
        output_dir: 输出目录
    """
    visualizer = EconomyVisualizer(model)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成图表
    key_fig = visualizer.plot_key_indicators(
        shock_period=shock_period,
        save_path=os.path.join(output_dir, 'key_indicators.png')
    )
    
    if shock_period is not None:
        shock_fig = visualizer.plot_shock_impact(
            shock_period=shock_period,
            save_path=os.path.join(output_dir, 'shock_impact.png')
        )
    
    # 导出数据
    visualizer.save_data_to_csv(output_dir)
    
    # 生成报告
    visualizer.create_summary_report(output_dir)
    
    print(f"\nVisualization and data export completed!")
    print(f"Output directory: {output_dir}")
    
    return visualizer
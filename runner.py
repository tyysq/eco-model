"""
经济模型主程序
Economic Model Main Runner

基于KISS原则的简洁主程序，提供：
1. 交互式参数设置
2. 模拟过程控制
3. 结果可视化和导出
4. 多种运行模式（交互/脚本）

避免复杂的GUI，使用命令行界面，便于理解和自动化。
"""

import os
import sys
import argparse
from typing import List, Optional, Tuple
import numpy as np

# 导入模型组件
from model import ProductionNetwork
from visualizer import quick_visualize, EconomyVisualizer
from config import params


class SimulationRunner:
    """
    模拟运行控制器
    
    负责：
    1. 用户交互和参数收集
    2. 模拟过程控制和监控
    3. 结果输出和可视化
    4. 错误处理和恢复
    """
    
    def __init__(self):
        """初始化运行器"""
        self.model = None
        self.shock_period = None
        self.total_periods = None
        
    def run_interactive(self):
        """
        交互式运行模式
        
        通过命令行提示用户输入参数，适合教学演示和参数探索。
        """
        print("=== Production Network Economic Model ===")
        print("Interactive Simulation Mode\n")
        
        # 显示模型基本信息
        self._display_model_info()
        
        # 获取用户输入
        shock_params = self._get_shock_parameters()
        simulation_params = self._get_simulation_parameters()
        
        # 运行模拟
        print("\n" + "="*50)
        print("Starting simulation...")
        
        self._run_simulation(
            tariff_rate=shock_params['tariff_rate'],
            export_quotas=shock_params['export_quotas'],
            shock_period=simulation_params['shock_period'],
            total_periods=simulation_params['total_periods']
        )
        
        # 生成结果
        self._generate_results()
        
        print("\nSimulation completed successfully!")
    
    def run_batch(self, tariff_rate: float, export_quotas: List[List[float]],
                  shock_period: int = 20, total_periods: int = 50,
                  output_dir: str = "output"):
        """
        批量运行模式
        
        直接使用提供的参数运行模拟，适合脚本化和批量实验。
        
        Args:
            tariff_rate: 关税税率 (0-1)
            export_quotas: 出口配额 [[country1_quotas], [country2_quotas]]
            shock_period: 冲击发生时期
            total_periods: 总模拟时期
            output_dir: 输出目录
        """
        print("=== Production Network Economic Model ===")
        print("Batch Simulation Mode\n")
        
        print(f"Parameters:")
        print(f"  Tariff Rate: {tariff_rate*100:.1f}%")
        print(f"  Export Quotas: {export_quotas}")
        print(f"  Shock Period: {shock_period}")
        print(f"  Total Periods: {total_periods}")
        print(f"  Output Directory: {output_dir}")
        
        # 运行模拟
        self._run_simulation(tariff_rate, export_quotas, shock_period, total_periods)
        
        # 生成结果
        self._generate_results(output_dir)
        
        print(f"\nBatch simulation completed!")
        print(f"Results saved to: {output_dir}")
    
    def _display_model_info(self):
        """显示模型基本信息"""
        print("Model Configuration:")
        print(f"  Countries: {len(params.N)}")
        print(f"  Industries per country: {params.N}")
        print(f"  Non-tradable sectors: {params.M}")
        print(f"  Production factors: {params.FACTORS}")
        print(f"  Price adjustment speed: {params.TAU}")
        print()
        
        # 验证参数
        if params.validate_parameters():
            print("✓ Model parameters validated successfully\n")
        else:
            print("⚠ Warning: Parameter validation issues detected\n")
    
    def _get_shock_parameters(self) -> dict:
        """获取冲击参数"""
        print("Shock Parameters:")
        print("-" * 30)
        
        # 关税税率
        while True:
            try:
                tariff_input = input("Enter tariff rate (e.g., 0.1 for 10%): ")
                tariff_rate = float(tariff_input)
                if 0 <= tariff_rate <= 1:
                    break
                else:
                    print("Please enter a value between 0 and 1")
            except ValueError:
                print("Please enter a valid number")
        
        # 出口配额
        export_quotas = []
        for country in range(len(params.N)):
            print(f"\nCountry {country + 1} export quotas:")
            country_quotas = []
            
            for industry in range(params.N[country]):
                while True:
                    try:
                        quota_input = input(f"  Industry {industry + 1}: ")
                        quota = float(quota_input)
                        if quota >= 0:
                            country_quotas.append(quota)
                            break
                        else:
                            print("  Please enter a non-negative value")
                    except ValueError:
                        print("  Please enter a valid number")
            
            export_quotas.append(country_quotas)
        
        return {
            'tariff_rate': tariff_rate,
            'export_quotas': export_quotas
        }
    
    def _get_simulation_parameters(self) -> dict:
        """获取模拟参数"""
        print("\nSimulation Parameters:")
        print("-" * 30)
        
        # 冲击时期
        while True:
            try:
                shock_input = input("Shock period (default: 20): ") or "20"
                shock_period = int(shock_input)
                if shock_period > 0:
                    break
                else:
                    print("Please enter a positive integer")
            except ValueError:
                print("Please enter a valid integer")
        
        # 总时期数
        while True:
            try:
                total_input = input("Total periods (default: 50): ") or "50"
                total_periods = int(total_input)
                if total_periods > shock_period:
                    break
                else:
                    print(f"Total periods must be greater than shock period ({shock_period})")
            except ValueError:
                print("Please enter a valid integer")
        
        return {
            'shock_period': shock_period,
            'total_periods': total_periods
        }
    
    def _run_simulation(self, tariff_rate: float, export_quotas: List[List[float]],
                       shock_period: int, total_periods: int):
        """运行模拟"""
        # 初始化模型
        self.model = ProductionNetwork()
        self.shock_period = shock_period
        self.total_periods = total_periods
        
        print(f"\nRunning simulation...")
        print(f"Progress: ", end="", flush=True)
        
        # 模拟过程
        for period in range(total_periods):
            # 显示进度
            if period % 5 == 0:
                progress = int((period / total_periods) * 20)
                print(f"\rProgress: [{'='*progress}{' '*(20-progress)}] {period}/{total_periods}", 
                      end="", flush=True)
            
            # 施加冲击
            if period == shock_period:
                print(f"\n  Applying shock at period {period + 1}...")
                self.model.apply_shock(tariff_rate, export_quotas)
            
            # 执行一步模拟
            self.model.step()
        
        print(f"\rProgress: [{'='*20}] {total_periods}/{total_periods} - Complete!")
    
    def _generate_results(self, output_dir: str = "output"):
        """生成和展示结果"""
        if self.model is None:
            print("Error: No simulation data available")
            return
        
        print(f"\nGenerating results...")
        
        # 创建可视化器
        visualizer = EconomyVisualizer(self.model)
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成图表
        print("  Creating charts...")
        key_fig = visualizer.plot_key_indicators(
            shock_period=self.shock_period,
            save_path=os.path.join(output_dir, 'key_indicators.png')
        )
        
        if self.shock_period is not None and self.model.pre_shock_state:
            shock_fig = visualizer.plot_shock_impact(
                shock_period=self.shock_period,
                save_path=os.path.join(output_dir, 'shock_impact.png')
            )
        
        # 导出数据
        print("  Exporting data...")
        visualizer.save_data_to_csv(output_dir)
        
        # 生成报告
        print("  Creating report...")
        report_file = visualizer.create_summary_report(output_dir)
        
        # 显示关键结果
        self._display_key_results()
        
        print(f"\nResults generated successfully!")
        print(f"Output directory: {os.path.abspath(output_dir)}")
        print(f"Key files:")
        print(f"  - Charts: key_indicators.png, shock_impact.png")
        print(f"  - Data: country_*_main_indicators.csv")
        print(f"  - Report: simulation_report.txt")
    
    def _display_key_results(self):
        """在控制台显示关键结果"""
        print("\n" + "="*50)
        print("KEY RESULTS SUMMARY")
        print("="*50)
        
        for country in range(2):
            state = self.model.get_current_state(country)
            print(f"\nCountry {country + 1} Final State:")
            print(f"  GDP (Household Income): {state.I:.4f}")
            print(f"  Utility Level: {self.model.utility_function(country, state):.4f}")
            print(f"  Total Export: {np.sum(state.Export):.4f}")
            print(f"  Industry Output: {[f'{y:.2f}' for y in state.Y]}")
        
        # 冲击影响分析
        if self.model.pre_shock_state:
            print(f"\n" + "-"*30)
            print("SHOCK IMPACT ANALYSIS")
            print("-"*30)
            
            for country in range(2):
                pre_state = self.model.pre_shock_state[country]
                current_state = self.model.get_current_state(country)
                
                # GDP变化
                gdp_change = ((current_state.I - pre_state.I) / pre_state.I) * 100 if pre_state.I > 0 else 0
                
                # 效用变化
                pre_utility = self.model.utility_function(country, pre_state)
                current_utility = self.model.utility_function(country, current_state)
                utility_change = ((current_utility - pre_utility) / pre_utility) * 100 if pre_utility > 0 else 0
                
                print(f"\nCountry {country + 1} Changes:")
                print(f"  GDP Change: {gdp_change:+.2f}%")
                print(f"  Utility Change: {utility_change:+.2f}%")


def create_example_scenarios():
    """创建一些示例场景用于演示"""
    scenarios = {
        'mild_tariff': {
            'name': 'Mild Tariff Shock',
            'tariff_rate': 0.1,
            'export_quotas': [[1.2, 1.0, 1.1, 1.0], [1.0, 1.2, 1.0, 1.1]],
            'description': '10% tariff with slight export quota increases'
        },
        'trade_war': {
            'name': 'Trade War Scenario',
            'tariff_rate': 0.25,
            'export_quotas': [[0.7, 0.8, 0.6, 0.9], [0.8, 0.7, 0.9, 0.6]],
            'description': '25% tariff with significant export quota reductions'
        },
        'supply_shock': {
            'name': 'Supply Chain Disruption',
            'tariff_rate': 0.05,
            'export_quotas': [[0.5, 1.0, 0.3, 1.0], [1.0, 0.4, 1.0, 0.6]],
            'description': '5% tariff with severe supply disruptions in key industries'
        }
    }
    return scenarios


def main():
    """主函数，处理命令行参数和程序流程"""
    parser = argparse.ArgumentParser(
        description='Production Network Economic Model Simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python runner.py
  
  # Batch mode with custom parameters
  python runner.py --batch --tariff 0.15 --quotas "[[1.2,1.0,1.1,1.0],[1.0,1.2,1.0,1.1]]"
  
  # Run example scenario
  python runner.py --scenario mild_tariff
  
  # Quick test run
  python runner.py --batch --tariff 0.1 --quotas "[[1.1,1.0,1.0,1.0],[1.0,1.1,1.0,1.0]]" --periods 30
        """
    )
    
    parser.add_argument('--batch', action='store_true', 
                       help='Run in batch mode (non-interactive)')
    parser.add_argument('--tariff', type=float, default=0.1,
                       help='Tariff rate (default: 0.1)')
    parser.add_argument('--quotas', type=str, 
                       default='[[1.0,1.0,1.0,1.0],[1.0,1.0,1.0,1.0]]',
                       help='Export quotas as nested list string')
    parser.add_argument('--shock-period', type=int, default=20,
                       help='Period when shock occurs (default: 20)')
    parser.add_argument('--periods', type=int, default=50,
                       help='Total simulation periods (default: 50)')
    parser.add_argument('--output', type=str, default='output',
                       help='Output directory (default: output)')
    parser.add_argument('--scenario', type=str, choices=['mild_tariff', 'trade_war', 'supply_shock'],
                       help='Run predefined scenario')
    parser.add_argument('--list-scenarios', action='store_true',
                       help='List available scenarios and exit')
    
    args = parser.parse_args()
    
    # 列出场景
    if args.list_scenarios:
        scenarios = create_example_scenarios()
        print("Available scenarios:")
        for key, scenario in scenarios.items():
            print(f"  {key}: {scenario['name']}")
            print(f"    {scenario['description']}")
            print()
        return
    
    # 创建运行器
    runner = SimulationRunner()
    
    try:
        if args.scenario:
            # 场景模式
            scenarios = create_example_scenarios()
            if args.scenario in scenarios:
                scenario = scenarios[args.scenario]
                print(f"Running scenario: {scenario['name']}")
                print(f"Description: {scenario['description']}\n")
                
                runner.run_batch(
                    tariff_rate=scenario['tariff_rate'],
                    export_quotas=scenario['export_quotas'],
                    shock_period=args.shock_period,
                    total_periods=args.periods,
                    output_dir=args.output
                )
            else:
                print(f"Unknown scenario: {args.scenario}")
                return
                
        elif args.batch:
            # 批量模式
            try:
                import ast
                export_quotas = ast.literal_eval(args.quotas)
            except:
                print("Error: Invalid quotas format. Use nested list like '[[1.0,1.0],[1.0,1.0]]'")
                return
            
            runner.run_batch(
                tariff_rate=args.tariff,
                export_quotas=export_quotas,
                shock_period=args.shock_period,
                total_periods=args.periods,
                output_dir=args.output
            )
        else:
            # 交互模式
            runner.run_interactive()
            
    except KeyboardInterrupt:
        print("\n\nSimulation interrupted by user.")
    except Exception as e:
        print(f"\nError during simulation: {e}")
        print("Please check your parameters and try again.")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
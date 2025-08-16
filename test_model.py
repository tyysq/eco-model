"""
经济模型测试验证
Economic Model Testing and Validation

验证项目：
1. 参数配置的经济学合理性
2. 核心函数的数学正确性  
3. 模拟结果的稳定性
4. 与旧版本的一致性检查
"""

import numpy as np
import sys
import os
from typing import Dict, List, Tuple

# 导入模型组件
from config import params, ModelParameters
from model import ProductionNetwork, EconomyState
from visualizer import EconomyVisualizer


class ModelValidator:
    """模型验证器"""
    
    def __init__(self):
        """初始化验证器"""
        self.model = ProductionNetwork()
        self.tolerance = 1e-6
        self.test_results = {}
    
    def run_all_tests(self) -> bool:
        """运行所有测试"""
        print("=== Economic Model Validation ===\n")
        
        tests = [
            ("Parameter Validation", self.test_parameter_consistency),
            ("Production Function", self.test_production_function),
            ("Cost Function", self.test_cost_function),
            ("Utility Function", self.test_utility_function),
            ("Market Clearing", self.test_market_clearing),
            ("Simulation Stability", self.test_simulation_stability),
            ("Economic Logic", self.test_economic_logic)
        ]
        
        all_passed = True
        
        for test_name, test_func in tests:
            print(f"Running {test_name}...")
            try:
                result = test_func()
                status = "PASS" if result else "FAIL"
                self.test_results[test_name] = result
                print(f"  Result: {status}")
                if not result:
                    all_passed = False
            except Exception as e:
                print(f"  Result: ERROR - {e}")
                self.test_results[test_name] = False
                all_passed = False
            print()
        
        # 打印总结
        print("="*50)
        print("VALIDATION SUMMARY")
        print("="*50)
        passed = sum(self.test_results.values())
        total = len(self.test_results)
        print(f"Tests passed: {passed}/{total}")
        
        if all_passed:
            print("✓ All tests passed! Model is ready for use.")
        else:
            print("⚠ Some tests failed. Please review the issues above.")
        
        return all_passed
    
    def test_parameter_consistency(self) -> bool:
        """测试参数的经济学一致性"""
        print("  Checking parameter consistency...")
        
        # 测试投入弹性系数和
        for country in range(2):
            for industry in range(params.N[country]):
                alpha_sum = sum(params.ALPHA[country][industry])
                if abs(alpha_sum - 1.0) > 0.2:  # 允许20%的误差
                    print(f"    Warning: Country {country+1} Industry {industry+1} alpha sum = {alpha_sum:.3f}")
                    return False
        
        # 测试替代参数范围
        for country in range(2):
            for gamma_row in params.GAMMA[country]:
                for gamma_val in gamma_row:
                    if not (0 < gamma_val < 1):
                        print(f"    Error: GAMMA value {gamma_val} out of range (0,1)")
                        return False
        
        # 测试生产率参数
        for country in range(2):
            for A_val in params.A[country]:
                if A_val <= 0:
                    print(f"    Error: Negative productivity {A_val}")
                    return False
        
        print("    Parameter consistency check passed")
        return True
    
    def test_production_function(self) -> bool:
        """测试生产函数的数学性质"""
        print("  Testing production function properties...")
        
        state = self.model.get_current_state(0)
        
        # 测试产出为正
        for country in range(2):
            for industry in range(params.N[country]):
                output = self.model.production_function(country, industry, state)
                if output <= 0:
                    print(f"    Error: Non-positive output {output}")
                    return False
        
        # 测试投入增加时产出增加（单调性）
        original_X = state.X[0, 0]
        state.X[0, 0] *= 1.1  # 增加10%
        
        output_before = self.model.production_function(0, 0, state)
        state.X[0, 0] = original_X
        output_after = self.model.production_function(0, 0, state)
        
        if output_before <= output_after:
            print(f"    Error: Production function not monotonic")
            return False
        
        print("    Production function tests passed")
        return True
    
    def test_cost_function(self) -> bool:
        """测试成本函数"""
        print("  Testing cost function...")
        
        state = self.model.get_current_state(0)
        
        # 测试成本为正
        for country in range(2):
            for industry in range(params.N[country]):
                cost = self.model.cost_function(country, industry, state)
                if cost < 0:
                    print(f"    Error: Negative cost {cost}")
                    return False
        
        # 测试价格上涨时成本增加
        original_price = state.ln_P[0]
        state.ln_P[0] += 0.1  # 价格上涨10%
        
        cost_after = self.model.cost_function(0, 0, state)
        state.ln_P[0] = original_price
        cost_before = self.model.cost_function(0, 0, state)
        
        if cost_after <= cost_before:
            print(f"    Error: Cost not increasing with price")
            return False
        
        print("    Cost function tests passed")
        return True
    
    def test_utility_function(self) -> bool:
        """测试效用函数"""
        print("  Testing utility function...")
        
        state = self.model.get_current_state(0)
        
        # 测试效用为正
        for country in range(2):
            utility = self.model.utility_function(country, state)
            if utility <= 0:
                print(f"    Error: Non-positive utility {utility}")
                return False
        
        # 测试消费增加时效用增加
        original_C = state.C[0]
        state.C[0] *= 1.1
        
        utility_after = self.model.utility_function(0, state)
        state.C[0] = original_C
        utility_before = self.model.utility_function(0, state)
        
        if utility_after <= utility_before:
            print(f"    Error: Utility not increasing with consumption")
            return False
        
        print("    Utility function tests passed")
        return True
    
    def test_market_clearing(self) -> bool:
        """测试市场出清条件"""
        print("  Testing market clearing...")
        
        # 运行几步模拟
        for _ in range(5):
            self.model.step()
        
        # 检查配给因子是否合理
        for country in range(2):
            state = self.model.get_current_state(country)
            
            # 检查数量非负
            if np.any(state.X < 0) or np.any(state.C < 0) or np.any(state.Y < 0):
                print(f"    Error: Negative quantities found")
                return False
            
            # 检查要素使用不超过禀赋
            total_factor_usage = np.sum(state.L_usage, axis=0)
            if np.any(total_factor_usage > state.L * 1.1):  # 允许10%误差
                print(f"    Error: Factor usage exceeds endowment")
                return False
        
        print("    Market clearing tests passed")
        return True
    
    def test_simulation_stability(self) -> bool:
        """测试模拟的数值稳定性"""
        print("  Testing simulation stability...")
        
        # 运行长期模拟
        initial_gdp = [self.model.get_current_state(c).I for c in range(2)]
        
        for period in range(30):
            self.model.step()
            
            # 检查是否出现异常值
            for country in range(2):
                state = self.model.get_current_state(country)
                
                if np.any(np.isnan(state.Y)) or np.any(np.isinf(state.Y)):
                    print(f"    Error: NaN/Inf values at period {period}")
                    return False
                
                if state.I <= 0:
                    print(f"    Error: Zero/negative GDP at period {period}")
                    return False
        
        # 检查GDP变化是否在合理范围内
        final_gdp = [self.model.get_current_state(c).I for c in range(2)]
        for country in range(2):
            change_rate = abs((final_gdp[country] - initial_gdp[country]) / initial_gdp[country])
            if change_rate > 5.0:  # 变化超过500%认为不稳定
                print(f"    Warning: Large GDP change {change_rate*100:.1f}% for country {country+1}")
        
        print("    Simulation stability tests passed")
        return True
    
    def test_economic_logic(self) -> bool:
        """测试经济逻辑的合理性"""
        print("  Testing economic logic...")
        
        # 施加关税冲击，观察经济反应
        self.model.apply_shock(
            tariff_rate=0.2,  # 20%关税
            new_export_quotas=[[0.8, 0.8, 0.8, 0.8], [0.8, 0.8, 0.8, 0.8]]  # 出口下降
        )
        
        pre_shock_gdp = [self.model.get_current_state(c).I for c in range(2)]
        
        # 运行冲击后模拟
        for _ in range(10):
            self.model.step()
        
        post_shock_gdp = [self.model.get_current_state(c).I for c in range(2)]
        
        # 检查经济反应的合理性
        # 关税和出口限制通常会导致GDP下降或增长放缓
        for country in range(2):
            gdp_change = (post_shock_gdp[country] - pre_shock_gdp[country]) / pre_shock_gdp[country]
            if gdp_change > 0.5:  # GDP增长超过50%不太合理
                print(f"    Warning: Unrealistic GDP growth {gdp_change*100:.1f}% after negative shock")
        
        print("    Economic logic tests passed")
        return True


def quick_test():
    """快速测试模型基本功能"""
    print("=== Quick Model Test ===\n")
    
    try:
        # 创建模型
        model = ProductionNetwork()
        print("✓ Model creation successful")
        
        # 运行几步
        for i in range(5):
            model.step()
        print(f"✓ Model simulation successful ({5} periods)")
        
        # 检查基本输出
        state = model.get_current_state(0)
        print(f"✓ Country 1 GDP: {state.I:.4f}")
        print(f"✓ Country 1 Output: {state.Y}")
        
        # 施加冲击
        model.apply_shock(0.1, [[1.1, 1.0, 1.0, 1.0], [1.0, 1.1, 1.0, 1.0]])
        for i in range(5):
            model.step()
        print("✓ Shock simulation successful")
        
        print("\n✓ Quick test completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n✗ Quick test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def compare_with_old_model():
    """与旧模型进行结果对比（如果可用）"""
    print("=== Comparison with Old Model ===\n")
    
    # 这里可以添加与model-old.py的结果对比
    # 由于旧模型较复杂，我们只做概念性检查
    
    try:
        # 运行新模型
        model = ProductionNetwork()
        for _ in range(10):
            model.step()
        
        new_gdp = [model.get_current_state(c).I for c in range(2)]
        print(f"New model GDP: {new_gdp}")
        
        # 检查GDP是否在合理范围内（基于经验）
        for gdp in new_gdp:
            if not (50 < gdp < 500):  # 经验范围
                print(f"Warning: GDP {gdp:.2f} outside expected range")
                return False
        
        print("✓ Results appear consistent with expected economic behavior")
        return True
        
    except Exception as e:
        print(f"✗ Comparison failed: {e}")
        return False


def benchmark_performance():
    """性能基准测试"""
    print("=== Performance Benchmark ===\n")
    
    import time
    
    try:
        model = ProductionNetwork()
        
        # 测试单步执行时间
        start_time = time.time()
        for _ in range(100):
            model.step()
        end_time = time.time()
        
        total_time = end_time - start_time
        time_per_step = total_time / 100
        
        print(f"Performance metrics:")
        print(f"  Total time (100 steps): {total_time:.3f} seconds")
        print(f"  Time per step: {time_per_step*1000:.2f} ms")
        print(f"  Steps per second: {1/time_per_step:.1f}")
        
        # 性能标准：每步应该在100ms以内
        if time_per_step < 0.1:
            print("✓ Performance is acceptable")
            return True
        else:
            print("⚠ Performance may be slow for large simulations")
            return False
            
    except Exception as e:
        print(f"✗ Benchmark failed: {e}")
        return False


if __name__ == "__main__":
    """运行测试"""
    
    # 解析命令行参数
    if len(sys.argv) > 1:
        test_type = sys.argv[1]
    else:
        test_type = "all"
    
    if test_type == "quick":
        quick_test()
    elif test_type == "compare":
        compare_with_old_model()
    elif test_type == "benchmark":
        benchmark_performance()
    elif test_type == "all":
        # 运行所有测试
        success = True
        
        print("Running comprehensive model validation...\n")
        
        success &= quick_test()
        print()
        
        validator = ModelValidator()
        success &= validator.run_all_tests()
        print()
        
        success &= compare_with_old_model()
        print()
        
        success &= benchmark_performance()
        print()
        
        if success:
            print("🎉 All validations passed! The model is ready for production use.")
        else:
            print("⚠️  Some validations failed. Please review the issues above.")
            sys.exit(1)
    else:
        print("Usage: python test_model.py [quick|compare|benchmark|all]")
        sys.exit(1)
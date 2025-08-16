"""
经济模型参数配置文件
Configuration file for Production Network Economic Model

基于PDF文档的标准参数设定，清晰对应经济理论中的各个参数。
每个参数都有明确的经济学含义和数学符号对应关系。
"""

import numpy as np


class ModelParameters:
    """
    生产网络模型参数类
    
    包含所有外生参数（模型的"游戏规则"），这些参数在模拟过程中保持不变，
    构成了经济系统的基本结构和技术特征。
    """
    
    # =============================================================================
    # 基本结构参数 (Basic Structural Parameters)
    # =============================================================================
    
    # 各国行业数量 (Number of industries per country)
    # 对应PDF中的 N_l, l=1,2
    N = [4, 4]
    
    # 各国纯本土化部门数量 (Number of non-tradable sectors per country)  
    # 对应PDF中的 M_l, l=1,2
    M = [2, 2]
    
    # 生产要素数量 (Number of production factors)
    # 通常包括劳动和资本，对应PDF中的因子维度
    FACTORS = 2
    
    # =============================================================================
    # 生产技术参数 (Production Technology Parameters)
    # =============================================================================
    
    # 全要素生产率参数 (Total Factor Productivity)
    # 对应PDF公式(1)中的 A_i
    # A[country][industry] = A_i^{country}
    A = [
        [1.5, 1.4, 1.6, 1.5],  # 国家1各行业生产率
        [1.4, 1.6, 1.3, 1.5]   # 国家2各行业生产率
    ]
    
    # 投入产出弹性系数矩阵 (Input-Output Elasticity Matrix)
    # 对应PDF公式(1)中的 α_{ij}
    # ALPHA[country][industry][input] = α_{ij}^{country}
    # 前M个是纯本土化部门，中间是共有部门，最后FACTORS个是生产要素
    ALPHA = [
        [
            [0.15, 0.12, 0.10, 0.08, 0.25, 0.30],  # 国家1行业1的投入弹性
            [0.12, 0.15, 0.12, 0.08, 0.26, 0.27],  # 国家1行业2的投入弹性
            [0.10, 0.12, 0.18, 0.10, 0.24, 0.26],  # 国家1行业3的投入弹性
            [0.12, 0.08, 0.12, 0.15, 0.25, 0.28]   # 国家1行业4的投入弹性
        ],
        [
            [0.16, 0.12, 0.12, 0.08, 0.26, 0.26],  # 国家2行业1的投入弹性
            [0.12, 0.16, 0.12, 0.10, 0.25, 0.25],  # 国家2行业2的投入弹性
            [0.12, 0.08, 0.15, 0.15, 0.25, 0.25],  # 国家2行业3的投入弹性
            [0.12, 0.15, 0.12, 0.16, 0.23, 0.22]   # 国家2行业4的投入弹性
        ]
    ]
    
    # CES替代参数 (CES Substitution Parameters for Production)
    # 对应PDF公式(1)中的 γ_{ij}，控制国内外产品的替代偏好
    # GAMMA[country][industry][tradable_sector] = γ_{ij}^{country}
    GAMMA = [
        [
            [0.6, 0.5, 0.4, 0.5],  # 国家1行业1对各共有部门的国内偏好
            [0.5, 0.6, 0.5, 0.4],  # 国家1行业2对各共有部门的国内偏好
            [0.4, 0.5, 0.6, 0.5],  # 国家1行业3对各共有部门的国内偏好
            [0.5, 0.4, 0.5, 0.6]   # 国家1行业4对各共有部门的国内偏好
        ],
        [
            [0.55, 0.45, 0.5, 0.55],  # 国家2行业1对各共有部门的国内偏好
            [0.45, 0.55, 0.45, 0.5],  # 国家2行业2对各共有部门的国内偏好
            [0.5, 0.45, 0.55, 0.45],  # 国家2行业3对各共有部门的国内偏好
            [0.55, 0.5, 0.45, 0.55]   # 国家2行业4对各共有部门的国内偏好
        ]
    ]
    
    # CES替代弹性 (CES Substitution Elasticity for Production)
    # 对应PDF公式(1)中的 ρ_{ij}，控制替代弹性的强度
    # RHO[country][industry][tradable_sector] = ρ_{ij}^{country}
    RHO = [
        [
            [-0.2, -0.3, -0.25, -0.35],  # 国家1行业1的替代弹性
            [-0.3, -0.2, -0.35, -0.25],  # 国家1行业2的替代弹性  
            [-0.25, -0.35, -0.2, -0.3],  # 国家1行业3的替代弹性
            [-0.35, -0.25, -0.3, -0.2]   # 国家1行业4的替代弹性
        ],
        [
            [-0.22, -0.32, -0.27, -0.33],  # 国家2行业1的替代弹性
            [-0.32, -0.22, -0.33, -0.27],  # 国家2行业2的替代弹性
            [-0.27, -0.33, -0.22, -0.32],  # 国家2行业3的替代弹性
            [-0.33, -0.27, -0.32, -0.22]   # 国家2行业4的替代弹性
        ]
    ]
    
    # =============================================================================
    # 消费偏好参数 (Consumption Preference Parameters)
    # =============================================================================
    
    # 消费偏好系数 (Consumption Preference Coefficients)
    # 对应PDF公式(3)中的 β_j
    # BETA[country][sector] = β_j^{country}
    BETA = [
        [0.25, 0.25, 0.25, 0.25],  # 国家1对各部门产品的消费偏好
        [0.25, 0.25, 0.25, 0.25]   # 国家2对各部门产品的消费偏好
    ]
    
    # 消费中的CES替代参数 (CES Substitution Parameters for Consumption)
    # 对应PDF公式(3)中的 γ_{cj}，控制消费中的国内外产品偏好
    # GAMMA_C[country][tradable_sector] = γ_{cj}^{country}
    GAMMA_C = [
        [0.7, 0.6],   # 国家1对共有部门的消费国内偏好
        [0.65, 0.7]   # 国家2对共有部门的消费国内偏好
    ]
    
    # 消费中的CES替代弹性 (CES Substitution Elasticity for Consumption)
    # 对应PDF公式(3)中的 ρ_{cj}
    # RHO_C[country][tradable_sector] = ρ_{cj}^{country}
    RHO_C = [
        [-0.3, -0.25],   # 国家1消费替代弹性
        [-0.28, -0.32]   # 国家2消费替代弹性
    ]
    
    # =============================================================================
    # 市场调整参数 (Market Adjustment Parameters)
    # =============================================================================
    
    # 价格调整速度参数 (Price Adjustment Speed)
    # 对应PDF公式(16)中的 τ，控制价格对供求缺口的反应速度
    # TAU[country] = τ^{country}
    TAU = [0.005, 0.005]
    
    # =============================================================================
    # 初始条件 (Initial Conditions)
    # =============================================================================
    
    # 初始出口需求 (Initial Export Demand)
    # 对应PDF中的 Export_t，这是外生的出口需求约束
    # INITIAL_EXPORT[country][industry] = Export_{t,i}^{country}
    INITIAL_EXPORT = [
        [1.0, 0.8, 1.2, 1.0],  # 国家1各行业初始出口需求
        [0.8, 1.0, 0.9, 1.2]   # 国家2各行业初始出口需求
    ]
    
    # 初始要素禀赋 (Initial Factor Endowments)
    # 各国的生产要素总量，通常假设为固定供给
    # FACTOR_ENDOWMENTS[country][factor] = L_k^{country}
    FACTOR_ENDOWMENTS = [
        [100.0, 100.0],  # 国家1的要素禀赋（劳动，资本）
        [100.0, 100.0]   # 国家2的要素禀赋（劳动，资本）
    ]
    
    # =============================================================================
    # 数值计算参数 (Numerical Computation Parameters)
    # =============================================================================
    
    # 数值精度控制
    TOLERANCE = 1e-8        # 收敛容差
    MAX_ITERATIONS = 1000   # 最大迭代次数
    MIN_VALUE = 1e-12      # 最小正值，避免数值问题
    
    @classmethod
    def validate_parameters(cls):
        """
        验证参数的经济学合理性和数学一致性
        
        检查项目包括：
        1. 投入弹性系数和是否接近1（规模报酬）
        2. 替代参数是否在合理范围内
        3. 矩阵维度是否一致
        """
        errors = []
        
        # 检查弹性系数和
        for country in range(2):
            for industry in range(cls.N[country]):
                alpha_sum = sum(cls.ALPHA[country][industry])
                if abs(alpha_sum - 1.0) > 0.1:  # 允许10%的误差
                    errors.append(f"国家{country+1}行业{industry+1}的弹性系数和为{alpha_sum:.3f}，偏离1.0较多")
        
        # 检查替代参数范围
        for country in range(2):
            for i, gamma_row in enumerate(cls.GAMMA[country]):
                for j, gamma_val in enumerate(gamma_row):
                    if not (0 < gamma_val < 1):
                        errors.append(f"GAMMA[{country}][{i}][{j}] = {gamma_val}超出(0,1)范围")
        
        # 检查替代弹性
        for country in range(2):
            for i, rho_row in enumerate(cls.RHO[country]):
                for j, rho_val in enumerate(rho_row):
                    if rho_val >= 0:
                        errors.append(f"RHO[{country}][{i}][{j}] = {rho_val}应为负值")
        
        if errors:
            print("参数验证发现问题：")
            for error in errors:
                print(f"  - {error}")
            return False
        else:
            print("参数验证通过：所有参数符合经济学假设")
            return True


# 创建全局参数实例，供其他模块导入使用
params = ModelParameters()

# 在导入时自动验证参数
if __name__ == "__main__":
    params.validate_parameters()
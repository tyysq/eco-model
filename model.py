"""
生产网络经济模型核心实现
Production Network Economic Model - Core Implementation

基于PDF文档的数学公式，实现两国多行业的供应链冲击传播模型。
每个函数都严格对应PDF中的经济学公式，便于理论验证和教学理解。

主要参考文献公式编号：
- 公式(1): 嵌套CES生产函数
- 公式(2): 成本函数  
- 公式(3): 效用函数
- 公式(6): 生产中的国内外替代比例
- 公式(8)-(11): 投入品需求调整
- 公式(12): 消费中的国内外替代比例  
- 公式(13)-(15): 消费品需求调整
- 公式(16): 价格调整机制
- 公式(17)-(19): 数量配给机制
"""

import numpy as np
import copy
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from config import params


@dataclass
class EconomyState:
    """
    经济状态数据结构
    
    包含某一时点的所有内生变量，这些变量在模型运行过程中动态更新。
    清晰分离状态数据与计算逻辑，符合函数式编程思想。
    """
    
    # 生产相关变量 (Production Variables)
    Y: np.ndarray              # 各行业总产出 Y_i
    X: np.ndarray              # 纯本土化部门中间品投入 X_{ij}
    X_I: np.ndarray            # 国内共有部门中间品投入 X_{ij}^I  
    X_O: np.ndarray            # 国外共有部门中间品投入 X_{ij}^O
    L_usage: np.ndarray        # 生产要素使用量 L_{ik}
    
    # 消费相关变量 (Consumption Variables)
    C: np.ndarray              # 纯本土化部门最终消费 C_j
    C_I: np.ndarray            # 国内共有部门最终消费 C_j^I
    C_O: np.ndarray            # 国外共有部门最终消费 C_j^O
    I: float                   # 家庭总收入 I
    
    # 价格变量 (Price Variables) - 使用对数形式便于计算
    ln_P: np.ndarray           # 国内产品价格对数 ln(P_j)
    ln_P_I: np.ndarray         # 国内共有部门价格对数 ln(P_j^I)
    ln_P_O: np.ndarray         # 国外竞品价格对数 ln(P_j^O)
    ln_P_factors: np.ndarray   # 生产要素价格对数 ln(P_{N+k})
    
    # 贸易相关变量 (Trade Variables)
    Export: np.ndarray         # 出口量 Export_i
    L: np.ndarray              # 要素禀赋 L_k^D


class ProductionNetwork:
    """
    生产网络经济模型主类
    
    实现PDF文档中的完整经济模型，包括：
    1. 嵌套CES生产函数和成本最小化
    2. 消费者效用最大化
    3. 市场出清和价格调整机制
    4. 国际贸易和冲击传播
    """
    
    def __init__(self):
        """初始化模型，设置基本参数和初始状态"""
        self.params = params
        self.countries = 2
        self.states = {}
        self.history = {}
        self.pre_shock_state = None
        
        # 初始化各国经济状态
        for country in range(self.countries):
            self.states[country] = self._create_initial_state(country)
            self.history[country] = self._create_history_container()
    
    def _create_initial_state(self, country: int) -> EconomyState:
        """
        创建初始经济状态
        
        设定各变量的期初值，基于经济均衡的合理假设。
        这些初值为模型的动态演化提供起点。
        
        Args:
            country: 国家索引 (0或1)
            
        Returns:
            EconomyState: 初始化的经济状态
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 基于经验值设定的初始数量（可调整）
        initial_quantities = {
            'X': np.array([
                [1.5, 1.2],
                [1.2, 1.5], 
                [1.3, 1.1],
                [1.1, 1.3]
            ])[:N_c, :M_c],
            
            'X_I': np.array([
                [1.6, 1.3],
                [1.3, 1.6],
                [1.4, 1.2], 
                [1.2, 1.4]
            ])[:N_c, :N_c - M_c],
            
            'X_O': np.array([
                [0.8, 0.6],
                [0.6, 0.8],
                [0.7, 0.5],
                [0.5, 0.7]
            ])[:N_c, :N_c - M_c],
            
            'L_usage': np.array([
                [5.0, 4.5],
                [4.5, 5.0],
                [4.8, 4.8],
                [5.0, 5.0]
            ])[:N_c, :self.params.FACTORS],
            
            'C': np.array([4.0, 3.5])[:M_c],
            'C_I': np.array([3.5, 3.2])[:N_c - M_c],
            'C_O': np.array([1.5, 1.8])[:N_c - M_c],
        }
        
        # 初始价格（对数形式，接近零表示价格接近1）
        initial_prices = {
            'ln_P': np.array([0.0, 0.1, -0.05, 0.05])[:N_c],
            'ln_P_I': np.array([0.0, 0.1, -0.05, 0.05])[:N_c],
            'ln_P_O': np.array([0.2, 0.15])[:N_c - M_c],
            'ln_P_factors': np.array([0.0, 0.05])[:self.params.FACTORS],
        }
        
        # 创建状态对象
        state = EconomyState(
            **initial_quantities,
            **initial_prices,
            Y=np.zeros(N_c),  # 将通过生产函数计算
            I=0.0,            # 将通过收入函数计算
            Export=np.array(self.params.INITIAL_EXPORT[country])[:N_c],
            L=np.array(self.params.FACTOR_ENDOWMENTS[country])[:self.params.FACTORS]
        )
        
        # 计算初始产出和收入
        self._update_output(country, state)
        self._update_income(country, state)
        
        return state
    
    def _create_history_container(self) -> Dict:
        """创建历史数据容器"""
        return {
            'Y': [], 'prices': [], 'income': [], 'utility': [], 'cost': [],
            'export': [], 'consumption': [], 'intermediate': []
        }
    
    # =========================================================================
    # 核心经济函数 - 严格对应PDF公式
    # =========================================================================
    
    def production_function(self, country: int, industry: int, state: EconomyState) -> float:
        """
        嵌套CES生产函数 - PDF公式(1)
        
        Y_i = A_i × [∏_{j=1}^{M} (X_{ij}/α_{ij})^{α_{ij}} × 
              ∏_{j=M+1}^{N} [(γ_{ij}X_{ij}^I)^{ρ_{ij}} + ((1-γ_{ij})X_{ij}^O)^{ρ_{ij}}]^{α_{ij}/ρ_{ij}} ×
              ∏_{k=1}^{F} (L_{ik}/α_{i,k+N})^{α_{i,k+N}}]
        
        这是嵌套CES形式的生产函数：
        1. 纯本土化部门：简单Cobb-Douglas组合
        2. 共有部门：国内外产品的CES组合
        3. 生产要素：Cobb-Douglas组合
        
        Args:
            country: 国家索引
            industry: 行业索引
            state: 当前经济状态
            
        Returns:
            float: 该行业的总产出 Y_i
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 全要素生产率
        A_i = self.params.A[country][industry]
        output = A_i
        
        # 第一部分：纯本土化部门投入 (j = 1, ..., M)
        for j in range(M_c):
            alpha_ij = self.params.ALPHA[country][industry][j]
            X_ij = state.X[industry, j]
            
            if alpha_ij > 0 and X_ij > self.params.MIN_VALUE:
                output *= (X_ij / alpha_ij) ** alpha_ij
        
        # 第二部分：国内外共有部门投入 (j = M+1, ..., N)
        for j in range(N_c - M_c):
            alpha_ij = self.params.ALPHA[country][industry][M_c + j]
            gamma_ij = self.params.GAMMA[country][industry][M_c + j]
            rho_ij = self.params.RHO[country][industry][M_c + j]
            
            X_I_ij = state.X_I[industry, j]
            X_O_ij = state.X_O[industry, j]
            
            if alpha_ij > 0:
                # CES组合：[γX^I)^ρ + ((1-γ)X^O)^ρ]^(α/ρ)
                term1 = (gamma_ij * X_I_ij) ** rho_ij
                term2 = ((1 - gamma_ij) * X_O_ij) ** rho_ij
                ces_aggregate = (term1 + term2) ** (alpha_ij / rho_ij)
                output *= ces_aggregate
        
        # 第三部分：生产要素投入 (k = 1, ..., F)
        for k in range(self.params.FACTORS):
            alpha_ik = self.params.ALPHA[country][industry][N_c + k]
            L_ik = state.L_usage[industry, k]
            
            if alpha_ik > 0 and L_ik > self.params.MIN_VALUE:
                output *= (L_ik / alpha_ik) ** alpha_ik
        
        return max(output, self.params.MIN_VALUE)
    
    def cost_function(self, country: int, industry: int, state: EconomyState) -> float:
        """
        成本函数 - PDF公式(2)
        
        C_i = ∑_{j=1}^{M} P_j X_{ij} + ∑_{j=M+1}^{N} (P_j^I X_{ij}^I + P_j^O X_{ij}^O) + ∑_{k=1}^{F} P_{N+k} L_{ik}
        
        总成本包括三部分：
        1. 纯本土化部门中间品成本
        2. 国内外共有部门中间品成本  
        3. 生产要素成本
        
        Args:
            country: 国家索引
            industry: 行业索引
            state: 当前经济状态
            
        Returns:
            float: 该行业的总生产成本 C_i
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        total_cost = 0.0
        
        # 纯本土化部门中间品成本
        for j in range(M_c):
            P_j = np.exp(state.ln_P[j])
            X_ij = state.X[industry, j]
            total_cost += P_j * X_ij
        
        # 国内外共有部门中间品成本
        for j in range(N_c - M_c):
            P_I_j = np.exp(state.ln_P_I[M_c + j])
            P_O_j = np.exp(state.ln_P_O[j])
            X_I_ij = state.X_I[industry, j]
            X_O_ij = state.X_O[industry, j]
            total_cost += P_I_j * X_I_ij + P_O_j * X_O_ij
        
        # 生产要素成本
        for k in range(self.params.FACTORS):
            P_k = np.exp(state.ln_P_factors[k])
            L_ik = state.L_usage[industry, k]
            total_cost += P_k * L_ik
        
        return total_cost
    
    def utility_function(self, country: int, state: EconomyState) -> float:
        """
        代表性消费者效用函数 - PDF公式(3)
        
        U = ∏_{j=1}^{M} (C_j/β_j)^{β_j} × ∏_{j=M+1}^{N} [(γ_{cj}C_j^I)^{ρ_{cj}} + ((1-γ_{cj})C_j^O)^{ρ_{cj}}]^{β_j/ρ_{cj}}
        
        效用函数也是嵌套CES形式：
        1. 纯本土化部门：Cobb-Douglas形式
        2. 共有部门：国内外产品的CES组合
        
        Args:
            country: 国家索引
            state: 当前经济状态
            
        Returns:
            float: 代表性消费者的总效用水平 U
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        utility = 1.0
        
        # 纯本土化部门消费的效用贡献
        for j in range(M_c):
            beta_j = self.params.BETA[country][j]
            C_j = max(state.C[j], self.params.MIN_VALUE)
            
            if beta_j > 0:
                utility *= (C_j / beta_j) ** beta_j
        
        # 国内外共有部门消费的效用贡献
        for j in range(N_c - M_c):
            beta_j = self.params.BETA[country][M_c + j]
            gamma_cj = self.params.GAMMA_C[country][j]
            rho_cj = self.params.RHO_C[country][j]
            
            C_I_j = max(state.C_I[j], self.params.MIN_VALUE)
            C_O_j = max(state.C_O[j], self.params.MIN_VALUE)
            
            if beta_j > 0:
                # CES组合的效用贡献
                term1 = (gamma_cj * C_I_j) ** rho_cj
                term2 = ((1 - gamma_cj) * C_O_j) ** rho_cj
                ces_utility = (term1 + term2) ** (beta_j / rho_cj)
                utility *= ces_utility
        
        return max(utility, self.params.MIN_VALUE)
    
    def compute_theta_production(self, country: int, state: EconomyState) -> np.ndarray:
        """
        计算生产中的国内外替代比例 - PDF公式(6)
        
        θ_{ij} = (γ_{ij}X_{ij}^I)^{ρ_{ij}} / [(γ_{ij}X_{ij}^I)^{ρ_{ij}} + ((1-γ_{ij})X_{ij}^O)^{ρ_{ij}}]
        
        这个比例反映了在CES组合中，企业实际选择使用国内产品的比重。
        
        Args:
            country: 国家索引
            state: 当前经济状态
            
        Returns:
            np.ndarray: 形状为(N, N-M)的矩阵，表示各行业对各共有部门国内产品的使用比例
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        theta = np.zeros((N_c, N_c - M_c))
        
        for i in range(N_c):
            for j in range(N_c - M_c):
                gamma_ij = self.params.GAMMA[country][i][M_c + j]
                rho_ij = self.params.RHO[country][i][M_c + j]
                
                X_I_ij = state.X_I[i, j]
                X_O_ij = state.X_O[i, j]
                
                # 计算CES权重
                numerator = (gamma_ij * X_I_ij) ** rho_ij
                denominator = numerator + ((1 - gamma_ij) * X_O_ij) ** rho_ij
                
                if denominator > self.params.MIN_VALUE:
                    theta[i, j] = numerator / denominator
                else:
                    theta[i, j] = gamma_ij  # 默认使用参数值
        
        return theta
    
    def compute_theta_consumption(self, country: int, state: EconomyState) -> np.ndarray:
        """
        计算消费中的国内外替代比例 - PDF公式(12)
        
        θ_{cj} = (γ_{cj}C_j^I)^{ρ_{cj}} / [(γ_{cj}C_j^I)^{ρ_{cj}} + ((1-γ_{cj})C_j^O)^{ρ_{cj}}]
        
        Args:
            country: 国家索引
            state: 当前经济状态
            
        Returns:
            np.ndarray: 形状为(N-M,)的向量，表示家庭部门对各共有部门国内产品的消费比例
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        theta_c = np.zeros(N_c - M_c)
        
        for j in range(N_c - M_c):
            gamma_cj = self.params.GAMMA_C[country][j]
            rho_cj = self.params.RHO_C[country][j]
            
            C_I_j = max(state.C_I[j], self.params.MIN_VALUE)
            C_O_j = max(state.C_O[j], self.params.MIN_VALUE)
            
            # 计算CES权重
            numerator = (gamma_cj * C_I_j) ** rho_cj
            denominator = numerator + ((1 - gamma_cj) * C_O_j) ** rho_cj
            
            if denominator > self.params.MIN_VALUE:
                theta_c[j] = numerator / denominator
            else:
                theta_c[j] = gamma_cj
        
        return theta_c
    
    # =========================================================================
    # 需求调整和市场机制
    # =========================================================================
    
    def compute_demand_adjustments(self, country: int, state: EconomyState, 
                                 theta: np.ndarray) -> Dict[str, np.ndarray]:
        """
        计算生产者的投入品需求调整 - PDF公式(8)-(11)
        
        基于成本最小化条件，计算各类投入品的需求调整量：
        - 公式(8): Δx_{ij} = ln α_{ij} + ln λ_i - ln P_j + ln Y_i - ln X_{ij}
        - 公式(9): Δx^I_{ij} = ln α_{ij} + ln λ_i + ln θ_{ij} + ln Y_i - ln P^I_j - ln X^I_{ij}
        - 公式(10): Δx^O_{ij} = ln α_{ij} + ln λ_i + ln(1-θ_{ij}) + ln Y_i - ln P^O_j - ln X^O_{ij}
        - 公式(11): Δl_{ik} = ln α_{ik} + ln λ_i - ln P_{N+k} + ln Y_i - ln L_{ik}
        
        Args:
            country: 国家索引
            state: 当前经济状态
            theta: 生产中的国内外替代比例矩阵
            
        Returns:
            Dict: 包含各类投入品需求调整量的字典
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 计算拉格朗日乘子（成本最小化的影子价格）
        lambda_vals = self._compute_lagrange_multipliers(country, state, theta)
        
        # 纯本土化部门中间品需求调整 - 公式(8)
        delta_x = np.zeros((N_c, M_c))
        for i in range(N_c):
            for j in range(M_c):
                alpha_ij = self.params.ALPHA[country][i][j]
                if alpha_ij > 0:
                    delta_x[i, j] = (
                        np.log(alpha_ij) + np.log(lambda_vals[i])
                        - state.ln_P[j] + np.log(state.Y[i]) - np.log(state.X[i, j])
                    )
        
        # 国内共有部门中间品需求调整 - 公式(9)
        delta_x_I = np.zeros((N_c, N_c - M_c))
        for i in range(N_c):
            for j in range(N_c - M_c):
                alpha_ij = self.params.ALPHA[country][i][M_c + j]
                if alpha_ij > 0:
                    delta_x_I[i, j] = (
                        np.log(alpha_ij) + np.log(lambda_vals[i]) + np.log(theta[i, j])
                        + np.log(state.Y[i]) - state.ln_P_I[M_c + j] - np.log(state.X_I[i, j])
                    )
        
        # 国外共有部门中间品需求调整 - 公式(10)
        delta_x_O = np.zeros((N_c, N_c - M_c))
        for i in range(N_c):
            for j in range(N_c - M_c):
                alpha_ij = self.params.ALPHA[country][i][M_c + j]
                if alpha_ij > 0:
                    delta_x_O[i, j] = (
                        np.log(alpha_ij) + np.log(lambda_vals[i]) + np.log(1 - theta[i, j])
                        + np.log(state.Y[i]) - state.ln_P_O[j] - np.log(state.X_O[i, j])
                    )
        
        # 生产要素需求调整 - 公式(11)
        delta_L = np.zeros((N_c, self.params.FACTORS))
        for i in range(N_c):
            for k in range(self.params.FACTORS):
                alpha_ik = self.params.ALPHA[country][i][N_c + k]
                if alpha_ik > 0:
                    delta_L[i, k] = (
                        np.log(alpha_ik) + np.log(lambda_vals[i])
                        - state.ln_P_factors[k] + np.log(state.Y[i]) - np.log(state.L_usage[i, k])
                    )
        
        return {
            'delta_x': delta_x,
            'delta_x_I': delta_x_I, 
            'delta_x_O': delta_x_O,
            'delta_L': delta_L
        }
    
    def compute_consumption_adjustments(self, country: int, state: EconomyState,
                                      theta_c: np.ndarray) -> Dict[str, np.ndarray]:
        """
        计算消费者的消费品需求调整 - PDF公式(13)-(15)
        
        基于效用最大化条件，计算各类消费品的需求调整量：
        - 公式(13): Δc_j = ln β_j + ln I - ln P_j - ln C_j
        - 公式(14): Δc^I_j = ln β_j + ln I + ln θ_{cj} - ln P^I_j - ln C^I_j  
        - 公式(15): Δc^O_j = ln β_j + ln I + ln(1-θ_{cj}) - ln P^O_j - ln C^O_j
        
        Args:
            country: 国家索引
            state: 当前经济状态
            theta_c: 消费中的国内外替代比例向量
            
        Returns:
            Dict: 包含各类消费品需求调整量的字典
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 纯本土化部门产品消费调整 - 公式(13)
        delta_c = np.zeros(M_c)
        for j in range(M_c):
            beta_j = self.params.BETA[country][j]
            if beta_j > 0:
                delta_c[j] = (
                    np.log(beta_j) + np.log(state.I)
                    - state.ln_P[j] - np.log(state.C[j])
                )
        
        # 国内共有部门产品消费调整 - 公式(14)
        delta_c_I = np.zeros(N_c - M_c)
        for j in range(N_c - M_c):
            beta_j = self.params.BETA[country][M_c + j]
            if beta_j > 0:
                delta_c_I[j] = (
                    np.log(beta_j) + np.log(state.I) + np.log(theta_c[j])
                    - state.ln_P_I[M_c + j] - np.log(state.C_I[j])
                )
        
        # 国外共有部门产品消费调整 - 公式(15)
        delta_c_O = np.zeros(N_c - M_c)
        for j in range(N_c - M_c):
            beta_j = self.params.BETA[country][M_c + j]
            if beta_j > 0:
                delta_c_O[j] = (
                    np.log(beta_j) + np.log(state.I) + np.log(1 - theta_c[j])
                    - state.ln_P_O[j] - np.log(state.C_O[j])
                )
        
        return {
            'delta_c': delta_c,
            'delta_c_I': delta_c_I,
            'delta_c_O': delta_c_O
        }
    
    def _compute_lagrange_multipliers(self, country: int, state: EconomyState, 
                                    theta: np.ndarray) -> np.ndarray:
        """
        计算拉格朗日乘子 - PDF公式(7)
        
        这些乘子反映了成本最小化问题中的影子价格，
        用于后续的需求调整计算。
        """
        N_c = self.params.N[country] 
        M_c = self.params.M[country]
        lambda_vals = np.zeros(N_c)
        
        for i in range(N_c):
            A_i = self.params.A[country][i]
            lambda_i = 1.0 / A_i
            
            # 纯本土化部门贡献
            for j in range(M_c):
                alpha_ij = self.params.ALPHA[country][i][j]
                if alpha_ij > 0:
                    P_j = np.exp(state.ln_P[j])
                    lambda_i *= (alpha_ij / P_j) ** (-alpha_ij)
            
            # 共有部门贡献
            for j in range(N_c - M_c):
                alpha_ij = self.params.ALPHA[country][i][M_c + j]
                if alpha_ij > 0:
                    P_I_j = np.exp(state.ln_P_I[M_c + j])
                    P_O_j = np.exp(state.ln_P_O[j])
                    gamma_ij = self.params.GAMMA[country][i][M_c + j]
                    rho_ij = self.params.RHO[country][i][M_c + j]
                    theta_ij = theta[i, j]
                    
                    term1 = (alpha_ij * gamma_ij * theta_ij / P_I_j) ** rho_ij
                    term2 = (alpha_ij * (1 - gamma_ij) * (1 - theta_ij) / P_O_j) ** rho_ij
                    ces_term = (term1 + term2) ** (-alpha_ij / rho_ij)
                    lambda_i *= ces_term
            
            # 要素贡献
            for k in range(self.params.FACTORS):
                alpha_ik = self.params.ALPHA[country][i][N_c + k]
                if alpha_ik > 0:
                    P_k = np.exp(state.ln_P_factors[k])
                    lambda_i *= (alpha_ik / P_k) ** (-alpha_ik)
            
            lambda_vals[i] = max(lambda_i, self.params.MIN_VALUE)
        
        return lambda_vals
    
    # =========================================================================
    # 市场出清和动态更新
    # =========================================================================
    
    def update_prices(self, country: int, state: EconomyState, 
                     demand_adj: Dict, consumption_adj: Dict) -> np.ndarray:
        """
        价格调整机制 - PDF公式(16)
        
        Δp = τ × (总需求 - 总供给)
        
        价格根据超额需求进行调整：
        - 正的超额需求 → 价格上涨
        - 负的超额需求 → 价格下跌
        
        Args:
            country: 国家索引
            state: 当前经济状态
            demand_adj: 生产者需求调整
            consumption_adj: 消费者需求调整
            
        Returns:
            np.ndarray: 价格变化量向量
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 构建完整的投入使用矩阵和需求调整矩阵
        X_total = np.zeros((N_c, N_c + self.params.FACTORS))
        X_total[:, :M_c] = state.X
        X_total[:, M_c:N_c] = state.X_I
        X_total[:, N_c:] = state.L_usage
        
        delta_x_total = np.zeros((N_c, N_c + self.params.FACTORS))
        delta_x_total[:, :M_c] = demand_adj['delta_x']
        delta_x_total[:, M_c:N_c] = demand_adj['delta_x_I']
        delta_x_total[:, N_c:] = demand_adj['delta_L']
        
        # 计算中间需求
        planned_intermediate = X_total * np.exp(delta_x_total)
        total_intermediate_demand = np.sum(planned_intermediate, axis=0)
        
        # 计算最终需求
        final_demand = np.zeros(N_c + self.params.FACTORS)
        final_demand[:M_c] = state.C * np.exp(consumption_adj['delta_c'])
        final_demand[M_c:N_c] = state.C_I * np.exp(consumption_adj['delta_c_I'])
        
        # 加上出口需求
        export_demand = np.zeros(N_c + self.params.FACTORS)
        export_demand[:N_c] = state.Export
        
        # 总需求
        total_demand = total_intermediate_demand + final_demand + export_demand
        
        # 总供给
        total_supply = np.concatenate([state.Y, state.L])
        
        # 超额需求
        excess_demand = total_demand - total_supply
        
        # 价格调整
        tau = self.params.TAU[country]
        price_changes = tau * excess_demand
        
        return price_changes
    
    def update_quantities(self, country: int, state: EconomyState,
                         demand_adj: Dict, consumption_adj: Dict):
        """
        数量配给机制 - PDF公式(17)-(19)
        
        在非完全竞争市场中，实际交易量受供给约束：
        实际需求 = min(计划需求, 可供给量)
        
        配给因子 = 供给量 / 计划总需求
        
        Args:
            country: 国家索引  
            state: 当前经济状态（会被就地修改）
            demand_adj: 生产者需求调整
            consumption_adj: 消费者需求调整
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 计算计划需求
        planned_X = state.X * np.exp(demand_adj['delta_x'])
        planned_X_I = state.X_I * np.exp(demand_adj['delta_x_I'])
        planned_L = state.L_usage * np.exp(demand_adj['delta_L'])
        planned_C = state.C * np.exp(consumption_adj['delta_c'])
        planned_C_I = state.C_I * np.exp(consumption_adj['delta_c_I'])
        
        # 计算总需求
        total_demand = np.zeros(N_c + self.params.FACTORS)
        
        # 中间需求
        total_demand[:M_c] += np.sum(planned_X, axis=0)
        total_demand[M_c:N_c] += np.sum(planned_X_I, axis=0)
        total_demand[N_c:] += np.sum(planned_L, axis=0)
        
        # 最终需求
        total_demand[:M_c] += planned_C
        total_demand[M_c:N_c] += planned_C_I
        
        # 出口需求
        total_demand[:N_c] += state.Export
        
        # 总供给
        total_supply = np.concatenate([state.Y, state.L])
        
        # 计算配给因子
        # 原有代码：人为限制上限为1.0，导致供过于求时无法充分利用产能
        # rationing_factors = np.minimum(total_supply / np.maximum(total_demand, self.params.MIN_VALUE), 1.0)
        
        # 修改为直接比例，允许供过于求时完全满足需求
        rationing_factors = total_supply / np.maximum(total_demand, self.params.MIN_VALUE)
        
        # 更新实际使用量
        state.X = planned_X * rationing_factors[:M_c]
        state.X_I = planned_X_I * rationing_factors[M_c:N_c]
        state.L_usage = planned_L * rationing_factors[N_c:].reshape(1, -1)
        state.C = planned_C * rationing_factors[:M_c]
        state.C_I = planned_C_I * rationing_factors[M_c:N_c]
        
        # 更新出口量
        state.Export = state.Export * rationing_factors[:N_c]
        
        # 更新国外商品消费（受外汇约束）
        self._update_foreign_consumption(country, state, consumption_adj)
    
    def _update_foreign_consumption(self, country: int, state: EconomyState,
                                  consumption_adj: Dict):
        """
        更新国外商品消费，受出口收入约束 - PDF公式(20)-(21)
        
        国外商品购买受外汇收入限制：
        外汇收入 = 出口量 × 出口价格
        配给因子 = 外汇收入 / 计划外汇支出
        """
        N_c = self.params.N[country]
        M_c = self.params.M[country]
        
        # 计算出口收入
        export_prices = np.exp(state.ln_P[:N_c])
        export_income = np.dot(state.Export, export_prices)
        
        # 计算计划国外商品支出
        planned_X_O = state.X_O * np.exp(consumption_adj['delta_c_O'])
        planned_C_O = state.C_O * np.exp(consumption_adj['delta_c_O'])
        
        foreign_prices = np.exp(state.ln_P_O)
        
        planned_expenditure = (
            np.sum(planned_X_O * foreign_prices) +
            np.dot(planned_C_O, foreign_prices)
        )
        
        # 计算外汇配给因子
        # 原有代码：人为限制上限为1.0，导致外汇充足时无法充分利用
        # if planned_expenditure > self.params.MIN_VALUE:
        #     forex_rationing = min(export_income / planned_expenditure, 1.0)
        # else:
        #     forex_rationing = 1.0
        
        # 修改为直接比例，允许外汇充足时完全满足需求
        if planned_expenditure > self.params.MIN_VALUE:
            forex_rationing = export_income / planned_expenditure
        else:
            forex_rationing = 1.0
        
        # 更新国外商品消费
        state.X_O = planned_X_O * forex_rationing
        state.C_O = planned_C_O * forex_rationing
    
    def _update_output(self, country: int, state: EconomyState):
        """更新产出 - PDF公式(22)"""
        N_c = self.params.N[country]
        for i in range(N_c):
            state.Y[i] = self.production_function(country, i, state)
    
    def _update_income(self, country: int, state: EconomyState):
        """更新家庭收入 - PDF公式(23)"""
        factor_prices = np.exp(state.ln_P_factors)
        total_factor_usage = np.sum(state.L_usage, axis=0)
        state.I = np.dot(total_factor_usage, factor_prices)
    
    # =========================================================================
    # 模拟控制函数
    # =========================================================================
    
    def step(self):
        """执行一步模型迭代"""
        for country in range(self.countries):
            state = self.states[country]
            
            # 计算替代比例
            theta = self.compute_theta_production(country, state)
            theta_c = self.compute_theta_consumption(country, state)
            
            # 计算需求调整
            demand_adj = self.compute_demand_adjustments(country, state, theta)
            consumption_adj = self.compute_consumption_adjustments(country, state, theta_c)
            
            # 更新价格
            price_changes = self.update_prices(country, state, demand_adj, consumption_adj)
            N_c = self.params.N[country]
            
            state.ln_P += price_changes[:N_c]
            state.ln_P_I = state.ln_P.copy()  # 假设国内共有部门价格与总体价格一致
            state.ln_P_factors += price_changes[N_c:]
            
            # 更新数量
            self.update_quantities(country, state, demand_adj, consumption_adj)
            
            # 更新产出和收入
            self._update_output(country, state)
            self._update_income(country, state)
            
            # 记录历史数据
            self._record_history(country, state)
    
    def _record_history(self, country: int, state: EconomyState):
        """记录历史数据用于分析"""
        history = self.history[country]
        
        history['Y'].append(state.Y.copy())
        history['prices'].append(np.exp(state.ln_P).copy())
        history['income'].append(state.I)
        history['utility'].append(self.utility_function(country, state))
        history['cost'].append(sum(self.cost_function(country, i, state) for i in range(self.params.N[country])))
        history['export'].append(np.sum(state.Export))
        history['consumption'].append(np.mean(state.C))
        history['intermediate'].append(np.mean(state.X))
    
    def apply_shock(self, tariff_rate: float, new_export_quotas: List[List[float]]):
        """
        施加经济冲击
        
        Args:
            tariff_rate: 关税税率
            new_export_quotas: 新的出口配额
        """
        # 保存冲击前状态
        self.pre_shock_state = copy.deepcopy(self.states)
        
        # 关税冲击：提高国外商品价格
        for country in range(self.countries):
            self.states[country].ln_P_O += np.log(1 + tariff_rate)
        
        # 配额冲击：改变出口需求
        for country in range(self.countries):
            self.states[country].Export = np.array(new_export_quotas[country])
    
    def get_current_state(self, country: int) -> EconomyState:
        """获取当前经济状态"""
        return self.states[country]
    
    def get_history(self, country: int) -> Dict:
        """获取历史数据"""
        return self.history[country]
#include <cmath>
/**
 * @file ChemNonEqTTvStateModel.h
 *
 * @brief Provides ChemNonEqTTvStateModel.
 */

/*
 * Copyright 2014-2020 von Karman Institute for Fluid Dynamics (VKI)
 *
 * This file is part of MUlticomponent Thermodynamic And Transport
 * properties for IONized gases in C++ (Mutation++) software package.
 *
 * Mutation++ is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 *
 * Mutation++ is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with Mutation++.  If not, see
 * <http://www.gnu.org/licenses/>.
 */

#include "StateModel.h"
#include "AutoRegistration.h"
#include "Thermodynamics.h"
#include "Transport.h"

#include <Eigen/Dense>

using namespace Eigen;

namespace Mutation {
    namespace Thermodynamics {

using namespace Mutation::Transfer;
using namespace Mutation::Utilities::Config;

/**
 * @ingroup statemodels
 *
 * Chemical Non-equilibrium 2-T StateModel. Thermal nonequilibrium with
 * T = Tr and Tv = Tel = Te with finite rate chemistry.
 */
class ChemNonEqTTvStateModel : public StateModel
{
public:

     //Mutation::Transfer::TransferModel* p_transfer_model;

    ChemNonEqTTvStateModel(const Thermodynamics& thermo)
        : StateModel(thermo, 2, thermo.nSpecies())
    {
        mp_work1 = new double [thermo.nSpecies()];
        mp_work2 = new double [thermo.nSpecies()];
        mp_work3 = new double [thermo.nSpecies()];
        mp_work4 = new double [thermo.nSpecies()];
    }

    ~ChemNonEqTTvStateModel()
    {
        delete [] mp_work1;
        delete [] mp_work2;
        delete [] mp_work3;
        delete [] mp_work4;
    }

    /**
     * Sets the current state of the mixture.  Variable sets can be the
     * following:
     *   0: {species densities}, {total energy density, vib. energy density}
     *   1: {species densities} and {T, Tv}
     */
    void setState(
        const double* const p_mass, const double* const p_energy,
        const int vars = 0)
    {
        const int ns = m_thermo.nSpecies();

        // Compute the species concentrations which are used through out this
        // method regardless of variable set
        double conc = 0.0;
        for (int i = 0; i < ns; ++i){
            // Check that species densities are at least positive
            assert(p_mass[i] >= 0.0);
            mp_X[i] = std::max(p_mass[i] / m_thermo.speciesMw(i), 0.0);
            conc += mp_X[i];
        }
        double elec = 0.0;
        if(m_thermo.hasElectrons())
            elec = mp_X[0];

        // Compute the temperatures and make sure the variable set is implemented
        switch (vars) {
        case 0: {

            solveEnergies(p_mass, p_energy);

            break;
        }
        case 1:
            // Check that temperature is at least positive
            assert(p_energy[0] > 0.0);
            assert(p_energy[1] > 0.0);
            m_T = p_energy[0];
            m_Tv = p_energy[1];
            break;
        default:
            throw InvalidInputError("variable set", vars)
                << "This variable-set is not implemented in ChemNonEqStateModel"
                << ". Possible variable-sets are:\n"
                << "  0: (species densities, static energy density)\n"
                << "  1: (species densities, T and Tv)";
        }

        // Set Tr, Tel, and Te
        m_Tr = m_T;
        m_Tel = m_Te = m_Tv;

        // Compute the pressure and species mole fractions from T and rho_i
        for (int i = 0; i < ns; ++i)
            mp_X[i] /= conc;
        m_P = conc * RU * (m_T + (m_Tv - m_T) * elec / conc);
    }
    /**
     *  Add proper
     *   0: {species densities}, {total energy density, vib. energy density}
     *   1: {species densities} and {T, Tv}
     */
    void initializeTransferModel(Mutation::Mixture& mix)
    {
        typedef Factory<TransferModel> Factory;

        try {
            // Heavy particle terms
            addTransferTerm(0, Factory::create("OmegaVT", mix));
            addTransferTerm(0, Factory::create("OmegaCV", mix));
            addTransferTerm(0, Factory::create("OmegaCElec", mix));

            // Terms only included when electrons are present
            if (m_thermo.hasElectrons()) {
                addTransferTerm(0, Factory::create("OmegaET", mix));
                addTransferTerm(0, Factory::create("OmegaCE", mix));
                addTransferTerm(0, Factory::create("OmegaI", mix));
            }
        } catch (Error& e) {
            e << "\nWas trying to load a energy transfer model.";
            throw;
        }
    }

    void getTemperatures(double* const p_T) const {
        p_T[0] = T();
        p_T[1] = Tv();
    }

    void getEnergiesMass(double* const p_e)
    {
        int ns = m_thermo.nSpecies();
        m_thermo.speciesHOverRT(
            m_T, m_Tv, m_T, m_Tv, m_Tv, mp_work1, mp_work2, NULL, mp_work3, mp_work4, NULL);
        int offset = (m_thermo.hasElectrons() ? 1 : 0);

        for(int i = offset; i < ns; ++i)
            p_e[i] = (mp_work1[i] - 1.0)*m_T*RU/m_thermo.speciesMw(i);

        for(int i = offset; i < ns; ++i)
            p_e[i+ns] = (mp_work3[i] + mp_work4[i])*m_T*RU/m_thermo.speciesMw(i);

        if (m_thermo.hasElectrons()) {
            p_e[0] = (mp_work1[0]*m_T-m_Tv)*RU/m_thermo.speciesMw(0);
            p_e[ns] = (mp_work2[0]*m_T-m_Tv)*RU/m_thermo.speciesMw(0);
        }
    }

    void getEnthalpiesMass(double* const p_h)
    {
        int ns = m_thermo.nSpecies();
        m_thermo.speciesHOverRT(mp_work1, mp_work2, NULL, mp_work3, mp_work4, NULL);

        for(int i = 0; i < ns; ++i)
            p_h[i] = mp_work1[i]*m_T*RU/m_thermo.speciesMw(i);
        for(int i = 0; i < ns; ++i)
            p_h[i+ns] = (mp_work3[i] + mp_work4[i])*m_T*RU/m_thermo.speciesMw(i);
        if(m_thermo.hasElectrons())
            p_h[ns] = mp_work2[0]*m_T*RU/m_thermo.speciesMw(0);
    }

    void getCpsMass(double* const p_Cp)
    {
        int ns = m_thermo.nSpecies();
        int offset = (m_thermo.hasElectrons() ? 1 : 0);
        m_thermo.speciesCpOverR(
			m_T, m_Te, m_Tr, m_Tv, m_Tel, NULL, mp_work1, mp_work2, mp_work3, mp_work4);

        for(int i = offset; i < ns; ++i)
            p_Cp[i] = (mp_work1[i]+mp_work2[i])*RU/m_thermo.speciesMw(i);
        for(int i = offset; i < ns; ++i)
            p_Cp[i+ns] = (mp_work3[i]+mp_work4[i])*RU/m_thermo.speciesMw(i);
        if(m_thermo.hasElectrons()) {
            p_Cp[0] = 0.0;
            p_Cp[ns] = mp_work1[0]*RU/m_thermo.speciesMw(0);
        }
    }

    void getCvsMass(double* const p_Cv)
    {
        int ns = m_thermo.nSpecies();
        int offset = (m_thermo.hasElectrons() ? 1 : 0);
        m_thermo.speciesCpOverR(
			m_T, m_Tv, m_T, m_Tv, m_Tv, NULL, mp_work1, mp_work2, mp_work3, mp_work4);

        for(int i = offset; i < ns; ++i)
            p_Cv[i] = (mp_work1[i]+mp_work2[i]-1.0)*RU/m_thermo.speciesMw(i);
        for(int i = offset; i < ns; ++i)
            p_Cv[i+ns] = (mp_work3[i]+mp_work4[i])*RU/m_thermo.speciesMw(i);
        if(m_thermo.hasElectrons()) {
            p_Cv[0] = 0.0;
            p_Cv[ns] = (mp_work1[0]-1.0)*RU/m_thermo.speciesMw(0);
        }
    }

    void getTagModes(int* const p_tag)
    {
     	p_tag[0] = 1; p_tag[5] = 0; // Heavy translation
     	p_tag[1] = 0; p_tag[6] = 1; // Electron translation
     	p_tag[2] = 1; p_tag[7] = 0; // Rotation excitation
     	p_tag[3] = 0; p_tag[8] = 1; // Vibration excitation
     	p_tag[4] = 0; p_tag[9] = 1; // Electronic excitation
    }
  /**
  * @brief Get temperatures from total energy by solving a non-linear system
  *
  * @param p_rhoi - "vector of the partial densities
  * @param p_rhoe - total and internal mass energy
  */

    void solveEnergies(
        const double* const p_rhoi,
        const double* const p_rhoe)
    {
        // REV29D3B2:
        // Independent TR and VE convergence criteria.

        const double atol_tr = 1.0e-10;
        const double rtol_tr = 1.0e-10;

        const double atol_ve = 1.0e-12;
        const double rtol_ve = 1.0e-10;

        const int imax = 100;

        Map<const VectorXd> rhoi(
            p_rhoi, m_thermo.nSpecies());

        const double density = rhoi.sum();

        static VectorXd yi;
        yi = rhoi / density;

        const Vector2d emix =
            Map<const Vector2d>(p_rhoe) / density;

        static Matrix<
            double, Dynamic, Dynamic, RowMajor> ei;

        static Matrix<
            double, Dynamic, Dynamic, RowMajor> ci;

        ei.resize(2, m_thermo.nSpecies());
        ci.resize(2, m_thermo.nSpecies());

        const double target_tr = emix[0] - emix[1];
        const double target_ve = emix[1];

        const double tol_tr =
            atol_tr + rtol_tr * std::abs(target_tr);

        const double tol_ve =
            atol_ve + rtol_ve * std::abs(target_ve);

        Vector2d f, e, cv;

        getEnergiesMass(ei.data());

        e = ei * yi;
        f = e - emix;

        auto converged = [&]() -> bool {

            const double f_tr = f[0] - f[1];
            const double f_ve = f[1];

            return
                std::isfinite(f_tr) &&
                std::isfinite(f_ve) &&
                std::isfinite(tol_tr) &&
                std::isfinite(tol_ve) &&
                std::abs(f_tr) <= tol_tr &&
                std::abs(f_ve) <= tol_ve;
        };

        int i = 0;

        const char* failure = "iteration limit";

        while (!converged() && i < imax) {

            getCvsMass(ci.data());
            cv = ci * yi;

            if (!std::isfinite(cv[0]) ||
                !std::isfinite(cv[1]) ||
                cv[0] <= 0.0 ||
                cv[1] < 0.0) {

                failure = "invalid heat capacity";
                break;
            }

            const double f_tr = f[0] - f[1];
            const double f_ve = f[1];

            double next_Tv = m_Tv;
            double next_T  = m_T;

            if (std::abs(f_ve) > tol_ve) {

                if (cv[1] <= 0.0) {
                    failure = "zero VE heat capacity";
                    break;
                }

                next_Tv = std::max(
                    m_Tv - f_ve / cv[1],
                    0.1 * m_Tv);
            }

            if (std::abs(f_tr) > tol_tr) {

                next_T = std::max(
                    m_T - f_tr / cv[0],
                    0.1 * m_T);
            }

            if (!std::isfinite(next_T) ||
                !std::isfinite(next_Tv) ||
                next_T <= 0.0 ||
                next_Tv <= 0.0) {

                failure = "invalid temperature update";
                break;
            }

            if (next_T == m_T &&
                next_Tv == m_Tv) {

                failure = "temperature stagnation";
                break;
            }

            m_T  = next_T;
            m_Tv = next_Tv;

            getEnergiesMass(ei.data());

            e = ei * yi;
            f = e - emix;

            ++i;
        }

        if (!converged()) {

            const double f_tr = f[0] - f[1];
            const double f_ve = f[1];

            std::cout
                << "Warning, didn't converge temperatures"
                << " [REV29D3B2]"
                << " | reason = " << failure
                << " | iterations = " << i
                << " | residual_tr = " << f_tr
                << " | residual_ve = " << f_ve
                << " | tolerance_tr = " << tol_tr
                << " | tolerance_ve = " << tol_ve
                << " | eta_tr = "
                << std::abs(f_tr) / tol_tr
                << " | eta_ve = "
                << std::abs(f_ve) / tol_ve
                << " | T_h = " << m_T
                << " | T_ve = " << m_Tv
                << " | e_total = " << emix[0]
                << " | e_ve = " << emix[1]
                << std::endl;
        }

    } // Fine della funzione solveEnergies()


private:
    double* mp_work1;
    double* mp_work2;
    double* mp_work3;
    double* mp_work4;

}; // class ChemNonEqStateModel

// Register the state model
Utilities::Config::ObjectProvider<
    ChemNonEqTTvStateModel, StateModel> chem_non_eq_TTv("ChemNonEqTTv");

    } // namespace Thermodynamics
} // namespace Mutation

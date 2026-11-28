/**
 * Copyright (c) 2026, RTE (http://www.rte-france.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.openloadflow.ac.equations.vector.gpu;

import com.powsybl.commons.report.ReportNode;
import com.powsybl.ieeecdf.converter.IeeeCdfNetworkFactory;
import com.powsybl.iidm.network.Network;
import com.powsybl.iidm.network.test.EurostagTutorialExample1Factory;
import com.powsybl.loadflow.LoadFlowParameters;
import com.powsybl.math.matrix.SparseMatrixFactory;
import com.powsybl.openloadflow.OpenLoadFlowParameters;
import com.powsybl.openloadflow.ac.AcJacobianMatrix;
import com.powsybl.openloadflow.ac.AcLoadFlowContext;
import com.powsybl.openloadflow.ac.AcLoadFlowParameters;
import com.powsybl.openloadflow.ac.AcloadFlowEngine;
import com.powsybl.openloadflow.ac.equations.AcEquationType;
import com.powsybl.openloadflow.ac.equations.AcVariableType;
import com.powsybl.openloadflow.equations.EquationSystem;
import com.powsybl.openloadflow.equations.fixed.FixedEquationSystem;
import com.powsybl.openloadflow.equations.fixed.FixedStructure;
import com.powsybl.openloadflow.graph.EvenShiloachGraphDecrementalConnectivityFactory;
import com.powsybl.openloadflow.network.EurostagFactory;
import com.powsybl.openloadflow.network.HvdcNetworkFactory;
import com.powsybl.openloadflow.network.LfNetwork;
import com.powsybl.openloadflow.network.ShuntNetworkFactory;
import com.powsybl.openloadflow.network.VoltageControlNetworkFactory;
import com.powsybl.openloadflow.network.ZeroImpedanceNetworkFactory;
import com.powsybl.openloadflow.network.impl.LfNetworkLoaderImpl;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.TreeMap;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Shadow of the device's placement against OLF's fixed structure, without a GPU: on the same solved equation system,
 * which row each active equation is written on by OLF's {@link FixedEquationSystem} (the slot of the variable it is
 * placed with, as its variable's row in the state vector) and by the device's activation
 * ({@link GpuAcActivationExtractor#extractActivation}: the stable row whose target is that equation's).
 *
 * <p>Each active equation is counted as on the same row in both, on different rows (one of them relocates it), or
 * placed by one side only. Only the coverage is asserted: both place the same active equations. The rows they differ
 * on are what replacing the device's own placement by OLF's has to account for; the report prints them by equation
 * type.
 *
 * @author Gautier Bureau {@literal <gautier.bureau at rte-france.com>}
 */
class FixedStructureShadowTest {

    private record Shadow(Map<String, int[]> byType, int onlyOlf, int onlyDevice) {
    }

    private static Shadow shadow(Supplier<Network> networkSupplier, Consumer<LoadFlowParameters> settings) {
        Network network = networkSupplier.get();
        LoadFlowParameters parameters = new LoadFlowParameters();
        OpenLoadFlowParameters parametersExt = OpenLoadFlowParameters.create(parameters);
        settings.accept(parameters);
        AcLoadFlowParameters acParameters = OpenLoadFlowParameters.createAcParameters(network, parameters, parametersExt,
                new SparseMatrixFactory(), new EvenShiloachGraphDecrementalConnectivityFactory<>(), false, false);
        LfNetwork lfNetwork = LfNetwork.load(network, new LfNetworkLoaderImpl(), acParameters.getNetworkParameters(), ReportNode.NO_OP).get(0);
        try (AcLoadFlowContext context = new AcLoadFlowContext(lfNetwork, acParameters)) {
            new AcloadFlowEngine(context).run();
            EquationSystem<AcVariableType, AcEquationType> es = context.getEquationSystem();
            AcJacobianMatrix jacobian = (AcJacobianMatrix) context.getJacobianMatrix();
            assertTrue(jacobian.isFixed(), "the CPU load flow solves on OLF's fixed structure");
            FixedEquationSystem<AcVariableType, AcEquationType> fixed = jacobian.getFixedJacobian().getFixedEquationSystem();
            FixedStructure<AcVariableType, AcEquationType> structure = fixed.getStructure();

            // OLF: the column of each active equation -> the row of the variable of the slot it holds, and its type
            int slots = structure.getSlotCount();
            int[] rows = new int[slots];
            int[] columns = new int[slots];
            fixed.getRowsAndColumnsOfSlots(rows, columns);
            Map<Integer, Integer> olfRowOfColumn = new TreeMap<>();
            Map<Integer, String> typeOfColumn = new TreeMap<>();
            for (int s = 0; s < slots; s++) {
                if (columns[s] >= 0) {
                    olfRowOfColumn.put(columns[s], rows[s]);
                    typeOfColumn.put(columns[s], structure.getType(fixed.getEquationOfSlot(s)).name());
                }
            }

            // the device: the stable row whose target is each equation's
            int n = es.getIndex().getSortedVariablesToFind().size();
            GpuAcActivation activation = GpuAcActivationExtractor.extractActivation(lfNetwork, es, n);
            Map<Integer, Integer> deviceRowOfColumn = new TreeMap<>();
            for (int r = 0; r < activation.targetMap().length; r++) {
                if (activation.targetMap()[r] >= 0) {
                    deviceRowOfColumn.put(activation.targetMap()[r], r);
                }
            }

            Map<String, int[]> byType = new TreeMap<>();   // type -> {same row, other row}
            int onlyOlf = 0;
            for (Map.Entry<Integer, Integer> e : olfRowOfColumn.entrySet()) {
                Integer deviceRow = deviceRowOfColumn.get(e.getKey());
                if (deviceRow == null) {
                    onlyOlf++;
                    continue;
                }
                int[] counts = byType.computeIfAbsent(typeOfColumn.get(e.getKey()), k -> new int[2]);
                counts[deviceRow.equals(e.getValue()) ? 0 : 1]++;
            }
            int onlyDevice = (int) deviceRowOfColumn.keySet().stream().filter(c -> !olfRowOfColumn.containsKey(c)).count();
            return new Shadow(byType, onlyOlf, onlyDevice);
        }
    }

    private static void report(String name, Shadow shadow) {
        StringBuilder line = new StringBuilder("FIXED_SHADOW ").append(name).append(':');
        shadow.byType().forEach((type, counts) -> line.append(' ').append(type).append(" same=").append(counts[0])
                .append(" moved=").append(counts[1]));
        line.append(" onlyOlf=").append(shadow.onlyOlf()).append(" onlyDevice=").append(shadow.onlyDevice());
        System.out.println(line);
    }

    private static void check(String name, Supplier<Network> network, Consumer<LoadFlowParameters> settings) {
        Shadow shadow = shadow(network, settings);
        report(name, shadow);
        assertEquals(0, shadow.onlyOlf(), name + ": active equations the device does not place");
        assertEquals(0, shadow.onlyDevice(), name + ": equations the device places that OLF does not");
    }

    @Test
    void plainBalancesAndVoltageTargets() {
        check("eurostag", () -> EurostagFactory.fix(EurostagTutorialExample1Factory.create()), p -> { });
        check("ieee14", IeeeCdfNetworkFactory::create14, p -> { });
    }

    @Test
    void remoteVoltageControl() {
        check("generator remote control", VoltageControlNetworkFactory::createWithGeneratorRemoteControl,
                p -> OpenLoadFlowParameters.get(p).setVoltageRemoteControl(true));
    }

    @Test
    void transformerAndShuntVoltageControl() {
        // continuous controls: their equations are in the system the Newton solves
        check("transformer voltage control", VoltageControlNetworkFactory::createNetworkWithT2wt,
                p -> {
                    p.setTransformerVoltageControlOn(true);
                    OpenLoadFlowParameters.get(p).setTransformerVoltageControlMode(OpenLoadFlowParameters.TransformerVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL);
                });
        check("shunt voltage control", ShuntNetworkFactory::createWithGeneratorAndShunt,
                p -> {
                    p.setShuntCompensatorVoltageControlOn(true);
                    OpenLoadFlowParameters.get(p).setShuntVoltageControlMode(OpenLoadFlowParameters.ShuntVoltageControlMode.WITH_GENERATOR_VOLTAGE_CONTROL);
                });
    }

    @Test
    void zeroImpedanceBranches() {
        check("zero impedance sub network", ZeroImpedanceNetworkFactory::createWith3BusesNonImpedantSubNetwork, p -> { });
        check("zero impedance with voltage control", ZeroImpedanceNetworkFactory::createWithVoltageControl, p -> { });
    }

    @Test
    void hvdcAcEmulation() {
        check("hvdc ac emulation", HvdcNetworkFactory::createHvdcInAcEmulationInSymetricNetwork, p -> { });
    }
}

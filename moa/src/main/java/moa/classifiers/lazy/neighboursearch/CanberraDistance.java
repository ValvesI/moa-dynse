/*
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

package moa.classifiers.lazy.neighboursearch;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;

/**
 * Implements the Canberra distance between instances.
 *
 * <p>The class attribute is excluded from the calculation. Canberra distance
 * already scales each component by the magnitude of its operands, so no
 * dataset-range normalization is applied.</p>
 */
public class CanberraDistance extends NormalizableDistance implements Cloneable {

    private static final long serialVersionUID = 1L;

    public CanberraDistance() {
        super();
    }

    public CanberraDistance(Instances data) {
        super(data);
    }

    @Override
    public String globalInfo() {
        return "Implements the Canberra distance between instances.";
    }

    @Override
    public double distance(Instance first, Instance second) {
        return distance(first, second, Double.POSITIVE_INFINITY);
    }

    @Override
    public double distance(Instance first, Instance second, double cutOffValue) {
        if (this.m_Data == null) {
            throw new IllegalStateException("No instances supplied.");
        }
        validate();

        double distance = 0.0;
        int classIndex = this.m_Data.classIndex();
        for (int attribute = 0; attribute < this.m_Data.numAttributes(); attribute++) {
            if (attribute != classIndex && this.m_ActiveIndices[attribute]) {
                distance += componentDistance(first.value(attribute), second.value(attribute));
                if (distance > cutOffValue) {
                    return Double.POSITIVE_INFINITY;
                }
            }
        }
        return distance;
    }

    /** Returns one component of the Canberra distance. */
    public static double componentDistance(double first, double second) {
        double denominator = Math.abs(first) + Math.abs(second);
        return denominator == 0.0 ? 0.0 : Math.abs(first - second) / denominator;
    }

    @Override
    protected double updateDistance(double currentDistance, double difference) {
        return currentDistance + difference;
    }
}

package moa.classifiers.incades.neighboursearch;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

import com.github.javacliparser.FloatOption;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;

import moa.classifiers.lazy.neighboursearch.CanberraDistance;
import moa.classifiers.lazy.neighboursearch.DistanceFunction;
import moa.classifiers.lazy.neighboursearch.NearestNeighbourSearch;

/**
 * Incremental KD-tree specialised for Canberra distance.
 *
 * <p>The tree keeps references to the instances in its caller-owned window.
 * Normal stream updates must use {@link #addInstance(Instance)} and
 * {@link #removeInstance(Instance)}. Rebuilds occur only when the inactive-node
 * ratio reaches beta or when the active tree size exceeds twice its size at the
 * previous rebuild.
 * {@link #setInstances(Instances)} exists only for compatibility with the MOA
 * neighbour-search API and builds an initial tree from a complete dataset.
 * The k-NN traversal uses the SEG pruning criterion from the IncA-DES paper:
 * only the Canberra term of the current split dimension is compared with the
 * worst candidate distance.</p>
 */
public final class KDTreeCanberra extends NearestNeighbourSearch {

    private static final long serialVersionUID = 1L;

    public FloatOption betaOption = new FloatOption(
            "beta", 'B',
            "Rebuild the tree when the proportion of inactive nodes reaches this threshold.",
            0.3, 0.0, 1.0);

    private final Map<Instance, Node> nodesByInstance = new IdentityHashMap<>();

    private Node root;
    private int dimensions = -1;
    private int classIndex = -1;
    private int activeSize;
    private int inactiveNodeCount;
    private int rebuildCount;
    private int sizeAtLastRebuild;
    private double[] lastDistances;

    public KDTreeCanberra() {
        this.m_DistanceFunction = new CanberraDistance();
    }

    @Override
    public void setDistanceFunction(DistanceFunction distanceFunction) {
        if (!(distanceFunction instanceof CanberraDistance)) {
            throw new IllegalArgumentException(
                    "KDTreeCanberra requires a CanberraDistance function.");
        }
        this.m_DistanceFunction = distanceFunction;
        if (this.m_Instances != null) {
            this.m_DistanceFunction.setInstances(this.m_Instances);
        }
    }

    /** Associates this tree with a DSEL window without inserting its contents. */
    public void attachTo(Instances instances) {
        this.m_Instances = instances;
        this.m_DistanceFunction.setInstances(instances);
        this.classIndex = instances.classIndex();
        this.dimensions = instances.numAttributes();
    }

    /**
     * Builds an initial tree from {@code instances}. Do not call this on each
     * stream update; use {@link #addInstance(Instance)} and
     * {@link #removeInstance(Instance)} instead.
     */
    @Override
    public void setInstances(Instances instances) {
        attachTo(instances);
        clear();
        this.rebuildCount = 0;
        List<Instance> initialInstances = new ArrayList<>(instances.numInstances());
        Map<Instance, Boolean> seenInstances = new IdentityHashMap<>();
        for (int index = 0; index < instances.numInstances(); index++) {
            Instance instance = instances.instance(index);
            validateSearchTarget(instance);
            if (seenInstances.put(instance, Boolean.TRUE) != null) {
                throw new IllegalArgumentException("The initial dataset contains the same instance reference twice.");
            }
            initialInstances.add(instance);
        }
        this.activeSize = initialInstances.size();
        this.root = buildBalanced(initialInstances, firstFeatureDimension());
        this.sizeAtLastRebuild = this.activeSize;
    }

    /** Adds one instance by reference without modifying the caller's window. */
    public void addInstance(Instance instance) {
        ensureCompatible(instance);
        if (this.nodesByInstance.containsKey(instance)) {
            throw new IllegalArgumentException("The instance is already present in this KD-tree.");
        }

        Node inserted = new Node(instance);
        if (this.root == null) {
            inserted.splitDimension = firstFeatureDimension();
            this.root = inserted;
        } else {
            insert(this.root, inserted);
        }
        this.nodesByInstance.put(instance, inserted);
        this.activeSize++;
        if (this.sizeAtLastRebuild == 0) {
            this.sizeAtLastRebuild = this.activeSize;
        } else if (isToRebuild()) {
            rebuild();
        }
    }

    /**
     * Removes an instance by object reference. The node is tombstoned so its
     * subtree remains valid until beta requests a rebuild.
     */
    public void removeInstance(Instance instance) {
        Node node = this.nodesByInstance.remove(instance);
        if (node == null) {
            throw new IllegalArgumentException("The instance reference is not present in this KD-tree.");
        }
        node.active = false;
        this.activeSize--;
        this.inactiveNodeCount++;
        if (this.activeSize == 0) {
            clear();
        } else if (isToRebuild()) {
            rebuild();
        }
    }

    /** MOA's update contract assumes the caller has already added the instance to its window. */
    @Override
    public void update(Instance instance) {
        addInstance(instance);
    }

    @Override
    public Instance nearestNeighbour(Instance target) {
        Instances neighbours = kNearestNeighbours(target, 1);
        if (neighbours.numInstances() == 0) {
            throw new IllegalStateException("The KD-tree has no active instances.");
        }
        return neighbours.instance(0);
    }

    @Override
    public Instances kNearestNeighbours(Instance target, int k) {
        if (k < 1) {
            throw new IllegalArgumentException("k must be greater than zero.");
        }
        if (this.m_Instances == null) {
            throw new IllegalStateException("Attach a DSEL window before searching the KD-tree.");
        }
        validateSearchTarget(target);

        PriorityQueue<Neighbour> neighbours = new PriorityQueue<>(
                Comparator.comparingDouble((Neighbour neighbour) -> neighbour.distance).reversed());
        List<Neighbour> kthNearestTies = new ArrayList<>();
        search(this.root, target, k, neighbours, kthNearestTies);

        Neighbour[] ordered = new Neighbour[neighbours.size() + kthNearestTies.size()];
        int neighbourIndex = 0;
        for (Neighbour neighbour : neighbours) {
            ordered[neighbourIndex++] = neighbour;
        }
        for (Neighbour neighbour : kthNearestTies) {
            ordered[neighbourIndex++] = neighbour;
        }
        java.util.Arrays.sort(ordered, Comparator.comparingDouble((Neighbour neighbour) -> neighbour.distance));
        this.lastDistances = new double[ordered.length];

        Instances result = new Instances(this.m_Instances, ordered.length);
        for (int index = 0; index < ordered.length; index++) {
            this.lastDistances[index] = ordered[index].distance;
            result.add(ordered[index].instance);
        }
        return result;
    }

    @Override
    public double[] getDistances() {
        if (this.lastDistances == null) {
            throw new IllegalStateException("Search for neighbours before requesting their distances.");
        }
        return this.lastDistances.clone();
    }

    public int size() {
        return this.activeSize;
    }

    /** Returns whether either rebuild condition defined for the stream tree was reached. */
    public boolean isToRebuild() {
        if (this.activeSize == 0) {
            return false;
        }
        int totalNodeCount = this.activeSize + this.inactiveNodeCount;
        boolean tooManyInactiveNodes = totalNodeCount > 0
                && (double) this.inactiveNodeCount / totalNodeCount >= this.betaOption.getValue();
        boolean treeDoubledInSize = this.sizeAtLastRebuild > 0
                && this.activeSize > this.sizeAtLastRebuild * 2;
        return tooManyInactiveNodes || treeDoubledInSize;
    }

    public int getNumRebuilds() {
        return this.rebuildCount;
    }

    private void insert(Node current, Node inserted) {
        int splitDimension = current.splitDimension;
        Node next = value(inserted.instance, splitDimension) < value(current.instance, splitDimension)
                ? current.left : current.right;
        if (next == null) {
            inserted.splitDimension = nextDimension(current.splitDimension);
            if (value(inserted.instance, splitDimension) < value(current.instance, splitDimension)) {
                current.left = inserted;
            } else {
                current.right = inserted;
            }
            return;
        }
        insert(next, inserted);
    }

    private void search(Node node, Instance target, int k, PriorityQueue<Neighbour> neighbours,
            List<Neighbour> kthNearestTies) {
        if (node == null) {
            return;
        }

        if (node.active) {
            considerCandidate(neighbours, new Neighbour(node.instance,
                    this.m_DistanceFunction.distance(target, node.instance)), k, kthNearestTies);
        }

        int splitDimension = node.splitDimension;
        Node near;
        Node far;
        if (node.left != null && node.right != null) {
            boolean goesLeft = value(target, splitDimension) < value(node.instance, splitDimension);
            near = goesLeft ? node.left : node.right;
            far = goesLeft ? node.right : node.left;
        } else if (node.left != null) {
            near = node.left;
            far = null;
        } else {
            near = node.right;
            far = null;
        }
        if (shouldSearchSubtree(target, node, k, neighbours)) {
            search(near, target, k, neighbours, kthNearestTies);
        }
        if (far != null && shouldSearchSubtree(target, node, k, neighbours)) {
            search(far, target, k, neighbours, kthNearestTies);
        }
    }

    private boolean shouldSearchSubtree(Instance target, Node node, int k,
            PriorityQueue<Neighbour> neighbours) {
        return neighbours.size() < k || segDistance(target, node) <= neighbours.peek().distance;
    }

    private void considerCandidate(PriorityQueue<Neighbour> neighbours, Neighbour candidate, int k,
            List<Neighbour> kthNearestTies) {
        if (neighbours.size() < k) {
            neighbours.offer(candidate);
            return;
        }

        double kthDistance = neighbours.peek().distance;
        int comparison = Double.compare(candidate.distance, kthDistance);
        if (comparison < 0) {
            Neighbour displacedCandidate = neighbours.poll();
            neighbours.offer(candidate);
            if (Double.compare(neighbours.peek().distance, kthDistance) < 0) {
                kthNearestTies.clear();
            } else {
                kthNearestTies.add(displacedCandidate);
            }
        } else if (comparison == 0) {
            kthNearestTies.add(candidate);
        }
    }

    /** Equation 3 from IncA-DES: the Canberra term at the split dimension. */
    private double segDistance(Instance target, Node node) {
        int splitDimension = node.splitDimension;
        return CanberraDistance.componentDistance(
                value(target, splitDimension), value(node.instance, splitDimension));
    }

    private void ensureCompatible(Instance instance) {
        if (this.m_Instances == null) {
            attachTo(instance.dataset());
        }
        validateSearchTarget(instance);
    }

    private void validateSearchTarget(Instance instance) {
        if (this.dimensions != instance.numAttributes()) {
            throw new IllegalArgumentException("The instance does not match the KD-tree header.");
        }
        for (int attribute = 0; attribute < this.dimensions; attribute++) {
            if (attribute != this.classIndex && instance.isMissing(attribute)) {
                throw new IllegalArgumentException("KDTreeCanberra does not support missing attribute values.");
            }
        }
    }

    private int nextDimension(int currentDimension) {
        int candidate = currentDimension;

        do {
            candidate = (candidate + 1) % this.dimensions;
        } while (candidate == this.classIndex);

        return candidate;
    }

    private int firstFeatureDimension() {
        for (int attribute = 0; attribute < this.dimensions; attribute++) {
            if (attribute != this.classIndex) {
                return attribute;
            }
        }
        throw new IllegalStateException("KDTreeCanberra requires at least one predictive attribute.");
    }

    private double value(Instance instance, int attribute) {
        return instance.value(attribute);
    }

    /** Rebuilds a balanced tree using only the still-active instance references. */
    private void rebuild() {
        List<Instance> activeInstances = new ArrayList<>(this.nodesByInstance.keySet());
        this.nodesByInstance.clear();
        this.root = buildBalanced(activeInstances, firstFeatureDimension());
        this.inactiveNodeCount = 0;
        this.sizeAtLastRebuild = this.activeSize;
        this.lastDistances = null;
        this.rebuildCount++;
    }

    private Node buildBalanced(List<Instance> instances, int splitDimension) {
        if (instances.isEmpty()) {
            return null;
        }

        instances.sort(Comparator.comparingDouble((Instance instance) -> value(instance, splitDimension)));
        double medianValue = value(instances.get((instances.size() - 1) / 2), splitDimension);
        int pivotIndex = 0;
        while (Double.compare(value(instances.get(pivotIndex), splitDimension), medianValue) != 0) {
            pivotIndex++;
        }

        Node node = new Node(instances.get(pivotIndex));
        node.splitDimension = splitDimension;
        this.nodesByInstance.put(node.instance, node);
        List<Instance> leftInstances = new ArrayList<>();
        List<Instance> rightInstances = new ArrayList<>();
        for (int index = 0; index < instances.size(); index++) {
            if (index == pivotIndex) {
                continue;
            }
            Instance instance = instances.get(index);
            if (value(instance, splitDimension) < medianValue) {
                leftInstances.add(instance);
            } else {
                rightInstances.add(instance);
            }
        }
        int nextSplitDimension = nextDimension(splitDimension);
        node.left = buildBalanced(leftInstances, nextSplitDimension);
        node.right = buildBalanced(rightInstances, nextSplitDimension);
        return node;
    }

    private void clear() {
        this.root = null;
        this.nodesByInstance.clear();
        this.activeSize = 0;
        this.inactiveNodeCount = 0;
        this.sizeAtLastRebuild = 0;
        this.lastDistances = null;
    }

    private static final class Neighbour {
        private final Instance instance;
        private final double distance;

        private Neighbour(Instance instance, double distance) {
            this.instance = instance;
            this.distance = distance;
        }
    }

    private static final class Node {
        private final Instance instance;
        private int splitDimension;
        private boolean active = true;
        private Node left;
        private Node right;

        private Node(Instance instance) {
            this.instance = instance;
            this.splitDimension = 0;
        }
    }
}

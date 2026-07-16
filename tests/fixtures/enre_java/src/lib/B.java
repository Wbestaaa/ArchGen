package lib;

interface LabelProvider {
    String label(String prefix);
}

public final class B implements LabelProvider {
    public static final String VALUE = "fixture";
    private final int count = 2;

    @Override
    public String label(String prefix) {
        String bodyCanary = "JAVA_PROVIDER_BODY_MUST_NOT_APPEAR";
        return prefix + VALUE + bodyCanary;
    }

    public String join(String prefix, int limit) {
        String bodyCanary = "JAVA_JOIN_BODY_MUST_NOT_APPEAR";
        return label(prefix) + Math.min(count, limit) + bodyCanary;
    }
}
